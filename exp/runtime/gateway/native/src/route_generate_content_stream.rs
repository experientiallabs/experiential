//! Live Gemini stream delivery using the shared input and output enforcement owners.

use super::{
    billed_empty_completion, header, log_stream_exit, mpsc, outward_event, price_stream_end,
    refusal_failure, seal_reasoning_candidate, send_bounded, served_headers, settle_stream_end,
    stream_outcome, track_event, unreported_empty_completion, Admission, AttemptGuard, Body, Bytes,
    CommittedAttempt, Delivery, Event, Failure, FailureClass, GenerateContentEncoder, HeaderValue,
    Instant, ReceiverStream, Response, StatusCode, StreamGuardrails, StreamOutcome, Usage,
};

pub(super) async fn stream_response(
    admission: Admission,
    guard: AttemptGuard,
    committed: CommittedAttempt,
    deadline: Instant,
    permit: crate::dispatch_capacity::DispatchPermit,
    incremental_guardrail: bool,
) -> Response {
    let (sender, receiver) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let header_pairs = served_headers(&admission, None, committed.served());
    let request_id = admission.request_id.clone();
    let phase_timeout = admission.phase_timeout(committed.depth);
    let task_hold = guard.hold_task();
    tokio::spawn(async move {
        let _task = task_hold;
        let _permit = permit;
        let mut guard = guard;
        let mut committed = committed;
        let mut delivery = Delivery::new(sender.clone(), false)
            .paced(committed.pace)
            .guarded(guard.input_latch.clone());
        let mut encoder = GenerateContentEncoder::new(
            &request_id,
            &admission.alias,
            admission.ignored_parameters.clone(),
            admission.include_thoughts,
        );
        encoder.set_reasoning_output(admission.reasoning_output_at(committed.depth));
        let mut usage: Option<Usage> = committed.usage.take();
        let mut tool_names: Vec<String> = std::mem::take(&mut committed.tool_names);
        let mut visible_refusal = committed.visible_refusal;
        let mut terminal: Option<Event> = None;
        let mut output_guardrails = StreamGuardrails::new(&request_id, incremental_guardrail);
        let mut empty_completion = false;

        macro_rules! fail_stream {
            ($failure:expr) => {{
                committed.relay.close_transport();
                log_stream_exit(&request_id, "provider_or_encoding_failure");
                let (failure, _) = delivery.terminal_failure($failure);
                guard
                    .settle("failed", usage.as_ref(), &tool_names, Some(&failure), true)
                    .await;
                emit_failure(&sender, deadline, &mut encoder, &failure).await;
                return;
            }};
        }

        guard.record_first_token(committed.relay.first_token_at());
        let mut prefix: std::collections::VecDeque<Event> = committed.prefix.drain(..).collect();
        let mut send_deadline = deadline;
        loop {
            if committed.relay.deadline_cut(deadline, &mut send_deadline) {
                fail_stream!(crate::relay::deadline_while_generating())
            }
            let event = if let Some(event) = prefix.pop_front() {
                event
            } else {
                match delivery
                    .next(
                        committed
                            .relay
                            .next_event(deadline, phase_timeout, guard.started),
                    )
                    .await
                {
                    Err(failure) => fail_stream!(failure),
                    Ok(None) => {
                        committed.relay.close_transport();
                        log_stream_exit(&request_id, "subscriber_closed");
                        guard.settle_cancelled(usage.as_ref(), &tool_names).await;
                        return;
                    }
                    Ok(Some(Ok(Some(event)))) => event,
                    Ok(Some(Ok(None))) => {
                        usage = committed.relay.usage_before_failure(usage.take());
                        fail_stream!(Failure::new(
                            FailureClass::MalformedResponse,
                            "provider stream ended without a terminal event",
                        ))
                    }
                    Ok(Some(Err(failure))) => {
                        usage = committed.relay.usage_before_failure(usage.take());
                        fail_stream!(failure)
                    }
                }
            };
            track_event(&event, &mut usage, &mut tool_names);
            if matches!(event, Event::Failed(_)) {
                usage = committed.relay.usage_before_failure(usage.take());
            }
            guard.record_first_token(committed.relay.first_token_at());
            let outward = outward_event(&event, &mut visible_refusal);
            let outward_events = match output_guardrails
                .release(&guard.bridge, outward, event.is_terminal())
                .await
            {
                Ok(events) => events,
                Err(failure) => fail_stream!(failure),
            };
            if event.is_terminal() {
                if let Err(failure) = delivery.finish_input() {
                    fail_stream!(failure);
                }
                committed.relay.close_transport();
                if matches!(event, Event::Completed | Event::StoppedAtSequence(_)) {
                    let candidate = match encoder.reasoning_carrier_candidate() {
                        Ok(candidate) => candidate,
                        Err(_) => {
                            fail_stream!(Failure::new(
                                FailureClass::MalformedResponse,
                                "provider returned malformed reasoning continuation data",
                            ))
                        }
                    };
                    if !admission.reasoning_output_at(committed.depth).exposed {
                        match seal_reasoning_candidate(
                            &guard.bridge,
                            &request_id,
                            committed.depth,
                            candidate,
                        )
                        .await
                        {
                            Ok(Some(carrier)) => encoder.set_reasoning_content_carrier(carrier),
                            Ok(None) => {}
                            Err(failure) => fail_stream!(failure),
                        }
                    }
                    if !encoder.has_content()
                        && (billed_empty_completion(&event, usage.as_ref())
                            || unreported_empty_completion(&event, usage.as_ref()))
                    {
                        empty_completion = true;
                    }
                }
                terminal = Some(event.clone());
                let outcome = stream_outcome(
                    &event,
                    visible_refusal || encoder.refusal_seen(),
                    &outward_events,
                    empty_completion,
                );
                let settled = match outcome {
                    StreamOutcome::Refusal => {
                        // No refusal part on this surface: the encoder answers Google's
                        // error frame and the ledger records the typed refusal.
                        guard
                            .price_or_settle(
                                "failed",
                                usage.as_ref(),
                                &tool_names,
                                Some(&refusal_failure().boundary()),
                            )
                            .await
                    }
                    StreamOutcome::EmptyCompletion => {
                        guard
                            .price_or_settle(
                                "failed",
                                usage.as_ref(),
                                &tool_names,
                                Some(&Failure::empty_completion()),
                            )
                            .await
                    }
                    StreamOutcome::Terminal => {
                        price_stream_end(&mut guard, &event, usage.as_ref(), &tool_names).await
                    }
                };
                if !settled {
                    log_stream_exit(&request_id, "settlement_unavailable");
                    return;
                }
            }
            let outward_events = match delivery.pace(outward_events, deadline).await {
                Ok(events) => events,
                Err(failure) => fail_stream!(failure),
            };
            for outward in outward_events {
                let encoded = match encoder.feed(&outward) {
                    Ok(encoded) => encoded,
                    Err(_) => {
                        if terminal.is_some() {
                            log_stream_exit(&request_id, "terminal_encoding_failed");
                            return;
                        }
                        fail_stream!(Failure::new(
                            FailureClass::Internal,
                            "gateway could not encode the provider stream",
                        ))
                    }
                };
                for data in encoded {
                    if !match delivery.send(send_deadline, Bytes::from(data)).await {
                        Ok(sent) => sent,
                        Err(failure) => fail_stream!(failure),
                    } {
                        committed.relay.close_transport();
                        log_stream_exit(&request_id, "subscriber_closed_or_delivery_deadline");
                        settle_stream_end(
                            &mut guard,
                            terminal.as_ref(),
                            usage.as_ref(),
                            &tool_names,
                            true,
                        )
                        .await;
                        return;
                    }
                }
                if outward.is_terminal() {
                    drop(delivery);
                    drop(sender);
                    guard.settle_priced().await;
                    return;
                }
            }
        }
    });

    let body = Body::from_stream(ReceiverStream::new(receiver));
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8");
    for (name, value) in &header_pairs {
        if let (Ok(name), Ok(value)) = (
            header::HeaderName::try_from(name.as_str()),
            HeaderValue::try_from(value.as_str()),
        ) {
            builder = builder.header(name, value);
        }
    }
    builder
        .body(body)
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

/// Emit the sanitized failure frame (Google's error envelope as one data
/// frame) when the stream has not already reached a terminal.
async fn emit_failure(
    sender: &mpsc::Sender<Result<Bytes, std::io::Error>>,
    deadline: Instant,
    encoder: &mut GenerateContentEncoder,
    failure: &Failure,
) {
    if encoder.saw_terminal() {
        return;
    }
    let frames = encoder
        .feed(&Event::Failed(failure.clone()))
        .unwrap_or_default();
    let deadline = crate::respond::terminal_send_deadline(deadline);
    for frame in frames {
        if !send_bounded(sender, deadline, Bytes::from(frame)).await {
            return;
        }
    }
}
