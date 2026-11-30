//! Native Responses streaming, late input denial, and replay finalization.

use super::{
    capture_frame, configure_responses_encoder, emit_responses_failure, finish_stream_terminal,
    header, mpsc, outward_event, price_stream_end, reasoning_carrier_candidate,
    remember_continuation, seal_reasoning_candidate, served_headers, settle_stream_end,
    track_event, Admission, AppState, AttemptGuard, Body, Bytes, CommittedAttempt, Delivery, Event,
    Failure, FailureClass, HeaderValue, Instant, OwnerLease, ReceiverStream, Response,
    ResponsesRetention, ResponsesSseEncoder, StatusCode, StreamGuardrails, Usage,
};

#[allow(clippy::too_many_arguments)]
pub(super) async fn stream_responses(
    state: AppState,
    admission: Admission,
    guard: AttemptGuard,
    committed: CommittedAttempt,
    created_at: i64,
    deadline: Instant,
    permit: crate::dispatch_capacity::DispatchPermit,
    lease: Option<OwnerLease>,
    client_request_id: Option<String>,
    incremental_guardrail: bool,
) -> Response {
    let (sender, receiver) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let header_pairs = served_headers(&admission, client_request_id.as_deref(), committed.served());
    let request_id = admission.request_id.clone();
    let alias = admission.alias.clone();
    let envelope = admission.responses_envelope_at(committed.depth);
    let phase_timeout = admission.phase_timeout(committed.depth);
    let mut cached_headers = header_pairs.clone();
    cached_headers.sort();
    let task_hold = guard.hold_task();
    tokio::spawn(async move {
        let _task = task_hold;
        let _permit = permit;
        let mut guard = guard;
        let mut committed = committed;
        let mut lease = lease;
        let mut delivery = Delivery::new(sender.clone(), lease.is_some())
            .paced(committed.pace)
            .guarded(guard.input_latch.clone());
        // Keyed streams retain exact public frames through the publication tail.
        let mut capture: Vec<u8> = Vec::new();
        let mut replayable = lease.is_some();
        let mut encoder = ResponsesSseEncoder::new(&request_id, &alias, created_at, envelope);
        configure_responses_encoder(&mut encoder, &admission);
        let mut usage: Option<Usage> = committed.usage.take();
        let mut tool_names: Vec<String> = std::mem::take(&mut committed.tool_names);
        let mut visible_refusal = committed.visible_refusal;
        let mut terminal: Option<Event> = None;
        let mut retention = ResponsesRetention::default();
        let mut reasoning_content_carrier: Option<String> = None;
        // Withhold undecided deterministic redaction segments.
        let mut output_guardrails = StreamGuardrails::new(&request_id, incremental_guardrail);
        let terminal_frames: Vec<String>;

        macro_rules! fail_stream {
            ($failure:expr) => {{
                committed.relay.close_transport();
                let failure = $failure.boundary();
                if guard
                    .input_latch
                    .as_ref()
                    .and_then(|input| input.failure())
                    .is_some()
                {
                    crate::responses_retention::remember_input_denial(
                        &state.bridge,
                        &request_id,
                        deadline,
                    )
                    .await;
                    let frames = encoder
                        .feed(&Event::Failed(failure.clone()))
                        .unwrap_or_default();
                    if guard
                        .settle("failed", usage.as_ref(), &tool_names, Some(&failure), true)
                        .await
                    {
                        finish_stream_terminal(
                            &sender,
                            deadline,
                            &mut lease,
                            replayable,
                            &mut capture,
                            &cached_headers,
                            frames.into_iter().map(Bytes::from).collect(),
                        )
                        .await;
                    }
                    return;
                }
                emit_responses_failure(&sender, deadline, &mut encoder, &failure).await;
                guard
                    .settle("failed", usage.as_ref(), &tool_names, Some(&failure), true)
                    .await;
                return;
            }};
        }

        // Mirror any prefix-peeked first token before a start-frame send can cancel and drop it.
        guard.record_first_token(committed.relay.first_token_at());
        let start_frames = match encoder.start() {
            Ok(frames) => frames,
            Err(_) => {
                fail_stream!(Failure::new(
                    FailureClass::Internal,
                    "gateway could not encode the provider stream",
                ))
            }
        };
        for frame in start_frames {
            let data = Bytes::from(frame);
            let captured = capture.len();
            if lease.is_some() {
                replayable = capture_frame(&mut capture, &data, replayable);
                delivery.retain_replay(replayable);
            }
            if !match delivery.send(deadline, data).await {
                Ok(sent) => sent,
                Err(failure) => {
                    capture.truncate(captured);
                    fail_stream!(failure);
                }
            } {
                committed.relay.close_transport();
                guard.settle_cancelled(usage.as_ref(), &tool_names).await;
                return;
            }
        }

        let mut prefix: std::collections::VecDeque<Event> = committed.prefix.drain(..).collect();
        let mut send_deadline = deadline;
        'stream: loop {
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
            if !output_guardrails.enabled() {
                // A guarded stream retains what the caller actually saw, so
                // a continuation replays the redacted text, never the raw
                // completion; retention then runs over the released events.
                retention.track(&event);
            }
            // Mirror the relay's first-token time onto the guard as tokens stream.
            guard.record_first_token(committed.relay.first_token_at());
            let outward = outward_event(&event, &mut visible_refusal);
            // A byte that reaches the caller has already been through the
            // detector, and a terminal flushes whatever is still buffered.
            let guarded = output_guardrails.enabled();
            let outward_events = match output_guardrails
                .release(&guard.bridge, outward, event.is_terminal())
                .await
            {
                Ok(events) => events,
                Err(failure) => fail_stream!(failure),
            };
            // The terminal is recorded before its frames flush, so a
            // disconnect during the final flush still settles by the
            // provider's outcome instead of as a cancellation.
            if guarded {
                for released in &outward_events {
                    retention.track(released);
                }
            }
            if event.is_terminal() {
                if let Err(failure) = delivery.finish_input() {
                    fail_stream!(failure);
                }
                committed.relay.close_transport();
                terminal = Some(event.clone());
                if matches!(event, Event::Completed) {
                    let candidate = match reasoning_carrier_candidate(&retention.carrier_events) {
                        Ok(candidate) => candidate,
                        Err(_) => {
                            fail_stream!(Failure::new(
                                FailureClass::MalformedResponse,
                                "provider returned malformed reasoning continuation data",
                            ))
                        }
                    };
                    match seal_reasoning_candidate(
                        &guard.bridge,
                        &request_id,
                        committed.depth,
                        candidate,
                    )
                    .await
                    {
                        Ok(Some(carrier)) => {
                            if encoder
                                .set_reasoning_content_carrier(carrier.clone())
                                .is_err()
                            {
                                fail_stream!(Failure::new(
                                    FailureClass::MalformedResponse,
                                    "provider reasoning continuation could not be authenticated",
                                ))
                            }
                            reasoning_content_carrier = Some(carrier);
                        }
                        Ok(None) => {}
                        Err(failure) => fail_stream!(failure),
                    }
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
                        fail_stream!(Failure::new(
                            FailureClass::Internal,
                            "gateway could not encode the provider stream",
                        ))
                    }
                };
                if outward.is_terminal() {
                    terminal_frames = encoded;
                    break 'stream;
                }
                for data in encoded {
                    let data = Bytes::from(data);
                    let captured = capture.len();
                    if lease.is_some() {
                        replayable = capture_frame(&mut capture, &data, replayable);
                        delivery.retain_replay(replayable);
                    }
                    if !match delivery.send(send_deadline, data).await {
                        Ok(sent) => sent,
                        Err(failure) => {
                            capture.truncate(captured);
                            fail_stream!(failure);
                        }
                    } {
                        committed.relay.close_transport();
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
            }
        }

        // Retention runs before the terminal frames flush; a bounded
        // retention failure truncates the stream before its terminal, the
        // same observable behavior as the python service.
        let retained = matches!(terminal.as_ref(), Some(Event::Failed(failure))
            if failure.failure_class != FailureClass::Refusal)
            || remember_continuation(
                &state,
                &admission.request_id,
                &retention,
                reasoning_content_carrier.as_deref(),
            )
            .await
            .is_ok();
        // Price each terminal once (even a failed continuation write); failed quotes settle here.
        let settled = match terminal.as_ref() {
            Some(event) => price_stream_end(&mut guard, event, usage.as_ref(), &tool_names).await,
            None => true,
        };
        if !retained || !settled {
            guard.settle_priced().await;
            return;
        }
        if matches!(terminal, Some(Event::Failed(_))) {
            if let Some(mut owner) = lease.take() {
                owner.abandon().await;
            }
        }
        finish_stream_terminal(
            &sender,
            deadline,
            &mut lease,
            replayable,
            &mut capture,
            &cached_headers,
            terminal_frames.into_iter().map(Bytes::from).collect(),
        )
        .await;
        // Close the body before the durable write; the caller holds its terminal frames till then.
        drop(delivery);
        drop(sender);
        guard.settle_priced().await;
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
