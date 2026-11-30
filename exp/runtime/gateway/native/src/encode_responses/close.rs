//! Closing the assistant message items of the public Responses encoder,
//! split from `encode_responses` so the implementation stays within the
//! repository line budget.

use super::*;

impl ResponsesSseEncoder {
    /// Emit content and output completion for one assistant message.
    pub(super) fn close_message(
        &mut self,
        key: MessageKey,
        fallback_status: ProviderOutputItemStatus,
    ) -> Vec<String> {
        let (
            item_id,
            output_index,
            text,
            refusal,
            annotations,
            first_search_citation,
            text_started,
            refusal_started,
            text_done_logprobs,
            content_part_done_logprobs,
            item,
        ) = {
            let state = match self.messages.get_mut(&key) {
                Some(state) => state,
                None => return Vec::new(),
            };
            if state.done {
                return Vec::new();
            }
            state.done = true;
            if matches!(
                state.status,
                None | Some(ProviderOutputItemStatus::InProgress)
            ) {
                state.status = Some(fallback_status);
            }
            // The gateway's own search cites the synthetic (foreign-rung)
            // message it answered from; provider-keyed messages carry only
            // the provider's own annotations.
            let first_search_citation = state.annotations.len();
            if let (MessageKey::Synthetic, Some(web_search)) = (key, self.web_search.as_ref()) {
                state.annotations.extend(url_citations(
                    &state.text,
                    &web_search.results,
                    CitationShape::Responses,
                ));
            }
            (
                state.item_id.clone(),
                state.output_index,
                state.text.clone(),
                state.refusal.clone(),
                state.annotations.clone(),
                first_search_citation,
                state.text_started,
                state.refusal_started,
                state
                    .logprobs
                    .get(&0)
                    .and_then(|phases| phases.get("text_done"))
                    .cloned(),
                state
                    .logprobs
                    .get(&0)
                    .and_then(|phases| phases.get("content_part_done"))
                    .cloned(),
                state.item_at_phase(true, fallback_status, "item_done"),
            )
        };
        let mut frames: Vec<String> = Vec::new();
        let mut content_index = 0;
        if text_started {
            for (offset, annotation) in annotations[first_search_citation..].iter().enumerate() {
                frames.push(self.event(
                    "response.output_text.annotation.added",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": content_index,
                        "annotation_index": first_search_citation + offset,
                        "annotation": annotation,
                    }),
                ));
            }
            frames.push(self.event(
                "response.output_text.done",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": content_index,
                    "text": text,
                    "logprobs": text_done_logprobs.unwrap_or_else(|| json!([])),
                }),
            ));
            let mut part = json!({"type": "output_text", "text": text, "annotations": annotations});
            if let Some(records) = content_part_done_logprobs {
                part["logprobs"] = records;
            }
            frames.push(self.event(
                "response.content_part.done",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": content_index,
                    "part": part,
                }),
            ));
            content_index += 1;
        }
        if refusal_started {
            frames.push(self.event(
                "response.refusal.done",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": content_index,
                    "refusal": refusal,
                }),
            ));
            let part = json!({"type": "refusal", "refusal": refusal});
            frames.push(self.event(
                "response.content_part.done",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": content_index,
                    "part": part,
                }),
            ));
        }
        frames.push(self.event(
            "response.output_item.done",
            json!({
                "output_index": output_index,
                "item": item,
            }),
        ));
        frames
    }

    /// Whether an output item listed before `slot` has not emitted its
    /// `output_item.done` yet.
    ///
    /// A completed call waits for such an item: items complete in the order
    /// `response.completed.output` lists them. A chat-wire turn completes its
    /// calls while the progress message (and any reasoning) before them stays
    /// open until the terminal, and a client that records items as they
    /// complete (Codex) would otherwise replay the calls ahead of the message,
    /// a history Chat providers reject. `finish` closes items in output order.
    pub(super) fn earlier_item_open(&self, slot: OutputSlot) -> bool {
        self.output_order
            .iter()
            .take_while(|earlier| !earlier.same_item(slot))
            .any(|earlier| match *earlier {
                // A provider-reserved slot without state yet has emitted no
                // `output_item.added`, so it holds nothing back.
                OutputSlot::Message(key) => self.messages.get(&key).is_some_and(|s| !s.done),
                OutputSlot::Tool(index) => self.tools.get(&index).is_some_and(|s| !s.done),
                OutputSlot::Reasoning(index) => self.reasoning.get(&index).is_some_and(|s| !s.done),
                OutputSlot::HostedTool(index) => self.hosted.get(&index).is_some_and(|s| !s.done),
                OutputSlot::FireworksReasoning => self
                    .fireworks_reasoning
                    .as_ref()
                    .is_some_and(|state| !state.done),
            })
    }
}

impl ResponsesSseEncoder {
    /// End a rejected input without flushing provider content into terminal frames.
    pub(crate) fn reject_input(&mut self, failure: &Failure) -> Result<Vec<String>, PublicError> {
        self.input_denied = true;
        self.feed(&Event::Failed(failure.clone()))
    }

    /// Close open items and emit exactly one Responses terminal lifecycle event.
    pub(super) fn finish(
        &mut self,
        status: &str,
        failure: Option<&Failure>,
    ) -> Result<Vec<String>, PublicError> {
        // A turn holding a custom (freeform) call is never sealed (see
        // `ReasoningCarrierState::candidate`); its reasoning item serves without
        // an encrypted carrier, exactly like a tool-free turn.
        let sealable = !self.tools.values().any(|state| state.custom);
        if status == "completed" && !self.tools.is_empty() && sealable {
            if let Some(reasoning) = self.fireworks_reasoning.as_mut() {
                let carrier = self.reasoning_content_carrier.clone().ok_or_else(|| {
                    invalid_provider_stream(
                        "Responses Fireworks reasoning was not sealed by gateway authority.",
                    )
                })?;
                if self.envelope.include_encrypted_reasoning {
                    reasoning.encrypted_content = Some(carrier);
                }
            }
        }
        // An input denial must not flush buffered content through item-close frames
        // or repeat it in the final envelope after output delivery has been stopped.
        if self.input_denied {
            self.output_order.clear();
        }
        let mut frames = Vec::new();
        let fallback_status = if status == "completed" {
            ProviderOutputItemStatus::Completed
        } else {
            ProviderOutputItemStatus::Incomplete
        };
        for slot in self.output_order.clone() {
            match slot {
                OutputSlot::Message(key) if !self.messages[&key].done => {
                    let item_status = if key == MessageKey::Synthetic {
                        ProviderOutputItemStatus::Completed
                    } else {
                        fallback_status
                    };
                    frames.extend(self.close_message(key, item_status));
                }
                OutputSlot::Tool(index) if !self.tools[&index].done => {
                    let item_status = if self.provider_output_starts.contains_key(&index) {
                        fallback_status
                    } else {
                        ProviderOutputItemStatus::Completed
                    };
                    frames.extend(self.close_tool(index, item_status));
                }
                OutputSlot::Reasoning(index) if !self.reasoning[&index].done => {
                    let item_status = if self.provider_output_starts.contains_key(&index) {
                        fallback_status
                    } else {
                        ProviderOutputItemStatus::Completed
                    };
                    frames.extend(self.close_reasoning(index, item_status));
                }
                OutputSlot::HostedTool(index) if !self.hosted[&index].done => {
                    frames.extend(self.close_hosted(index));
                }
                OutputSlot::FireworksReasoning => {
                    frames.extend(self.close_route_reasoning(fallback_status));
                }
                OutputSlot::Message(_)
                | OutputSlot::Tool(_)
                | OutputSlot::Reasoning(_)
                | OutputSlot::HostedTool(_) => {}
            }
        }
        self.terminal = true;
        let event_name = format!("response.{status}");
        let frame = self.event(
            &event_name,
            json!({"response": self.response(status, failure)}),
        );
        frames.push(frame);
        Ok(frames)
    }
}
