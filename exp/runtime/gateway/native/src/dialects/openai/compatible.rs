//! The OpenAI-compatible Chat Completions frame mapping (split from
//! `openai.rs` for the module line budget): incremental deltas, tool-call
//! fragments, exposure-gated reasoning content, and the `[DONE]` terminal.

use serde_json::Value;

use super::super::{
    finish_open_tools_relay, finish_open_tools_truncated, malformed, malformed_tool_call,
    parse_object, Normalizer,
};
use crate::errors::Failure;
use crate::events::{require_u64, Event, ToolAccumulator};

/// One optional wire text: absent or null reads as `None`, text as itself,
/// and any other JSON type is the malformed shape it always was.
fn wire_text(value: Option<&Value>, label: &str) -> Result<Option<String>, Failure> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(malformed(&format!("{label} must be text"))),
    }
}

/// Whether a choices-less chunk carries nothing a decoder would need: no
/// top-level key that any OpenAI-family shape uses for content, a finish, a
/// tool call, or an error. Everything else on such a frame is envelope
/// metadata — identity, timing, usage, Azure's prompt-filter report, and
/// provider-specific extras such as Novita's `sla_metrics` (a trailing
/// `choices: null` chunk with no usage; 48 attempts on 2026-09-15 failed a
/// finished stream closed on it under the earlier fixed allowlist). An
/// allowlist cannot keep up with what relays append; the content keys are
/// the closed set worth guarding.
fn is_metadata_only_frame(payload: &serde_json::Map<String, Value>) -> bool {
    const CONTENT_KEYS: [&str; 14] = [
        "delta",
        "message",
        "content",
        "text",
        "tool_calls",
        "function_call",
        "finish_reason",
        "refusal",
        "reasoning_content",
        "completion",
        "output",
        "candidates",
        "error",
        "detail",
    ];
    !payload
        .keys()
        .any(|key| CONTENT_KEYS.contains(&key.as_str()))
}

/// Process-wide mint counter: two streams decoded in the same clock tick
/// (or a clock that cannot be read) still receive distinct ids.
static SYNTHESIZED_CALL_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Mint a call id for a relay that streamed none. A client pairs its tool
/// result by this id and nothing else, and providers replay it, so it must
/// never collide: the wall clock separates turns, the process id separates
/// worker processes, the counter separates concurrent streams inside one, and
/// the tool index separates calls within a stream. Short enough for every
/// provider's replay bound.
fn synthesized_call_id(index: u32) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    let serial = SYNTHESIZED_CALL_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let process = std::process::id();
    format!("call_gw{index}_{nanos:x}_{process:x}_{serial:x}")
}

/// At most this many key names, each cut to this many characters, describe
/// an unrecognized frame shape in the malformed reason.
const FRAME_KEY_NAMES_LIMIT: usize = 8;
const FRAME_KEY_NAME_CHARS: usize = 32;

/// Above this many reported answer tokens, a natural `stop` that surfaced no
/// content or tool call is treated as upstream-dropped output and settled
/// Incomplete rather than a silent empty success. Small so a near-empty
/// natural end stays Completed, well below any real answer.
const EMPTY_OUTPUT_ANSWER_TOKEN_FLOOR: u64 = 16;

/// The sorted, bounded key names of one frame: its SHAPE for the ledger, with
/// no value ever read. A key is provider-supplied text, so only an
/// identifier-shaped one (ASCII alphanumerics, `_`, `.`, `-`) is named; any
/// other key (a newline, an ANSI escape, a delimiter) reads as
/// `non-identifier` so the reason stays one clean line.
fn frame_key_names(payload: &serde_json::Map<String, Value>) -> String {
    let mut keys: Vec<String> = payload
        .keys()
        .map(|key| {
            let identifier = !key.is_empty()
                && key
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
            if identifier {
                key.chars().take(FRAME_KEY_NAME_CHARS).collect()
            } else {
                "non-identifier".to_string()
            }
        })
        .collect();
    keys.sort();
    let shown = keys.len().min(FRAME_KEY_NAMES_LIMIT);
    let mut line = keys[..shown].join(", ");
    if keys.len() > shown {
        line.push_str(", …");
    }
    if line.is_empty() {
        line.push_str("none");
    }
    line
}

impl Normalizer {
    /// Parse gateway-requested Chat probabilities into the capture side buffer
    /// only, never into events (see `crate::capture::logprobs`).
    pub(crate) fn enable_logprobs_capture(&mut self) {
        self.chat_logprobs =
            crate::capture::logprobs::ChatProbabilities::Capture(Default::default());
    }

    /// Hand over the capture-only probabilities parsed since the last call.
    pub(crate) fn take_captured_logprobs(
        &mut self,
    ) -> Option<(Vec<crate::logprobs::ChoiceLogprobsDelta>, bool)> {
        self.chat_logprobs.take()
    }

    pub(in crate::dialects) fn feed_openai_compatible(
        &mut self,
        frame: &crate::sse::SseEvent,
    ) -> Result<Vec<Event>, Failure> {
        if frame.data == "[DONE]" {
            self.chat_logprobs.end_stream();
            return self.finish_openai_compatible_stream();
        }
        let payload = parse_object(&frame.data)?;
        // An OpenAI-compatible relay declaring failure inside the stream (or
        // an error-shaped body answered under HTTP 200 with no `choices`)
        // names the mechanism only here; the bounded detail rides the failure
        // into the ledger. The shared envelope reader covers every spelling
        // the family answers: the documented `error` object, xAI's string
        // `error`, and the flat vLLM / Novita / FastAPI objects.
        // The reader itself decides what is error-shaped: a frame with a
        // non-null `error`, or one carrying no `choices` that the reader
        // recognizes (a flat object needs an error marker, so an ordinary
        // chunk is never read as a failure).
        let document = Value::Object(payload.clone());
        let envelope = if payload.get("error").is_some_and(|value| !value.is_null())
            || !payload.contains_key("choices")
        {
            crate::error_envelope::openai_family_envelope(&document)
        } else {
            None
        };
        let raw_message = envelope.as_ref().and_then(|envelope| envelope.message);
        let parameter = envelope
            .as_ref()
            .and_then(|envelope| envelope.param.clone());
        if envelope.is_some() {
            let (code, message, parameter) = match envelope {
                Some(envelope) => {
                    // An aggregator's generic sentence yields to the upstream
                    // provider's own (OpenRouter metadata.raw), and so do its
                    // code and parameter decide the worded-refusal guard
                    // (`provider_refusal`). A raw that is not an envelope is
                    // never read as a worded refusal.
                    let upstream =
                        envelope
                            .error_object
                            .zip(envelope.message)
                            .and_then(|(error, message)| {
                                crate::param_attribution::upstream_relayed_message(error, message)
                                    .map(|sentence| {
                                        (
                                            sentence,
                                            crate::provider_refusal::aggregator_upstream(error),
                                        )
                                    })
                            });
                    match upstream {
                        Some((sentence, facts)) => {
                            let (code, named) =
                                facts.map_or((None, true), |facts| (facts.code, facts.parameter));
                            // The outer code still classifies the frame, save
                            // a wrapped typed refusal code (its own rules).
                            let typed = crate::stream_errors::is_refusal_code(code.as_deref());
                            let vetoed =
                                named || crate::provider_refusal::code_vetoes(code.as_deref());
                            let parameter = vetoed.then(|| "upstream".to_string()).or(parameter);
                            let code = if typed { code } else { envelope.code };
                            (code, Some(sentence), parameter)
                        }
                        None => (
                            envelope.code,
                            envelope.message.map(str::to_string),
                            parameter,
                        ),
                    }
                }
                None => (None, None, parameter),
            };
            return Ok(vec![Event::Failed(self.provider_stream_failure(
                "openai_compatible",
                code.as_deref(),
                raw_message,
                message.as_deref(),
                parameter.as_deref(),
            ))]);
        }
        let mut events = Vec::new();
        self.service_tier.observe(payload.get("service_tier"));
        // An aggregator names the upstream that serves the stream on each
        // chunk (OpenRouter `provider`, opted in by its metadata header); the
        // first label is kept for settlement so a zero-data-retention
        // dispatch records which retention-free endpoint answered.
        if let Some(Value::String(provider)) = payload.get("provider") {
            self.note_upstream_provider(provider);
        }
        if let Some(raw_usage) = payload.get("usage") {
            if !raw_usage.is_null() {
                self.usage = Some(
                    self.openai_usage
                        .update_chat(raw_usage)
                        .map_err(|message| malformed(&message))?,
                );
            }
        }
        // A frame without `choices` whose keys are all chunk metadata is a
        // relay's trailing usage-only chunk (Novita, 19 attempts in two days,
        // 2026-09-14..15): its usage was taken above and nothing else is
        // decoded from it. A choices-less frame carrying anything else, and
        // an explicitly non-array `choices`, stay malformed, and the reason
        // names the frame's KEY NAMES (never values) so the next unknown
        // shape a provider sends is diagnosable from the ledger.
        let choices = match payload.get("choices") {
            None | Some(Value::Null) if is_metadata_only_frame(&payload) => return Ok(events),
            Some(Value::Array(choices)) => choices,
            _ => {
                return Err(malformed(&format!(
                    "OpenAI-compatible choices must be an array (frame keys: {})",
                    frame_key_names(&payload)
                )))
            }
        };
        if choices.is_empty() {
            return Ok(events);
        }
        if choices.len() != 1 {
            return Err(malformed(
                "OpenAI-compatible stream must contain one choice",
            ));
        }
        let choice = choices[0]
            .as_object()
            .ok_or_else(|| malformed("OpenAI-compatible choice must be an object"))?;
        let choice_index = choice.get("index").and_then(Value::as_u64).unwrap_or(0);
        if self.chat_logprobs.requested_by_caller()
            && (choice_index != 0 || choice.get("index").is_some_and(|value| !value.is_u64()))
        {
            return Err(malformed("OpenAI-compatible stream choice index must be 0"));
        }
        if self.chat_logprobs.requested_by_caller() {
            if let Some(event) =
                crate::logprobs::parse(choice.get("logprobs"), choice_index as u32)?
            {
                events.push(Event::ChoiceLogprobsDelta(event));
            }
        } else if self.chat_logprobs.captures() {
            // Capture-only probabilities never fail or shape the caller's answer.
            // Answer text per channel: typed thinking or reference parts carry none.
            let text = |key: &str| -> String {
                match choice.get("delta").and_then(|delta| delta.get(key)) {
                    Some(Value::String(text)) => text.clone(),
                    Some(Value::Array(parts)) => parts
                        .iter()
                        .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
                        .filter_map(|part| part.get("text").and_then(Value::as_str))
                        .collect(),
                    _ => String::new(),
                }
            };
            let delta = choice.get("delta");
            // Exactly the reasoning value the decoder emits: a string only.
            let mut reasoning = delta
                .and_then(|delta| {
                    delta
                        .get("reasoning_content")
                        .filter(|value| !value.is_null())
                        .or_else(|| delta.get("reasoning"))
                })
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let (thinking, thinking_after_answer) = typed_thinking(delta);
            reasoning.push_str(&thinking);
            let present = |key: &str| {
                delta
                    .and_then(|delta| delta.get(key))
                    .is_some_and(|value| match value {
                        Value::Null => false,
                        Value::Array(items) => !items.is_empty(),
                        _ => true,
                    })
            };
            let output = crate::capture::logprobs::FrameOutput {
                content: text("content"),
                refusal: text("refusal"),
                reasoning,
                finishes: choice
                    .get("finish_reason")
                    .is_some_and(|reason| reason.is_string()),
                // Tool calls and images are output the text check cannot
                // spell; typed thinking after answer text in one frame cannot
                // be ordered reasoning first.
                opaque: present("tool_calls")
                    || present("function_call")
                    || present("images")
                    || thinking_after_answer,
            };
            self.chat_logprobs
                .retain(choice.get("logprobs"), choice_index as u32, &output);
        }
        // Azure asynchronous content-filter annotations carry no delta. Treat
        // their metadata-only choice as an empty delta, then still process the
        // finish reason below: an annotation can terminate with content_filter.
        // An explicitly invalid delta or an unrecognized missing-delta frame
        // remains malformed.
        let is_filter_annotation = ["content_filter_results", "content_filter_offsets"]
            .iter()
            .all(|field| choice.get(*field).is_some_and(Value::is_object));
        let empty_delta = serde_json::Map::new();
        let delta = match choice.get("delta") {
            Some(Value::Object(delta)) => delta,
            None if is_filter_annotation => &empty_delta,
            _ => return Err(malformed("OpenAI-compatible delta must be an object")),
        };
        match delta.get("content") {
            Some(Value::String(content)) if !content.is_empty() => {
                self.push_content(content, &mut events)?;
            }
            Some(Value::Array(parts)) => self.content_part_events(parts, &mut events)?,
            _ => {}
        }
        if let Some(images) = delta.get("images").filter(|value| !value.is_null()) {
            let images = images.as_array().ok_or_else(|| {
                malformed("Chat images must be an array").with_retry(false, false)
            })?;
            for image in images {
                let url = crate::image_output::chat_image(image)?;
                self.reserve_image_bytes(url.len())?;
                events.push(Event::Image(url));
            }
        }
        if let Some(Value::String(refusal)) = delta.get("refusal") {
            self.refusal_seen = true;
            self.model_refusal_seen = true;
            events.push(Event::RefusalDelta(refusal.clone()));
        }
        let reasoning = delta
            .get("reasoning_content")
            .filter(|value| !value.is_null())
            .or_else(|| delta.get("reasoning"));
        if self.reasoning_content_route_sha256.is_some() {
            match reasoning {
                None | Some(Value::Null) => {}
                Some(Value::String(text)) => self.push_reasoning_text(text, &mut events)?,
                Some(_) => return Err(malformed("Fireworks reasoning_content delta must be text")),
            }
        } else if let Some(text) = reasoning.and_then(Value::as_str) {
            self.push_reasoning_text(text, &mut events)?;
        }
        if let Some(raw_tools) = delta.get("tool_calls") {
            if !raw_tools.is_null() {
                let items = raw_tools
                    .as_array()
                    .ok_or_else(|| malformed("OpenAI-compatible tool_calls must be an array"))?;
                for value in items {
                    let item = value.as_object().ok_or_else(|| {
                        malformed("OpenAI-compatible tool call must be an object")
                    })?;
                    let index = require_u64(item, "index", "OpenAI-compatible tool index")
                        .map_err(|message| malformed(&message))?
                        as u32;
                    let function =
                        item.get("function")
                            .and_then(Value::as_object)
                            .ok_or_else(|| {
                                malformed("OpenAI-compatible tool function must be an object")
                            })?;
                    let restated_id = wire_text(item.get("id"), "OpenAI-compatible tool ID")?;
                    let restated_name =
                        wire_text(function.get("name"), "OpenAI-compatible tool name")?;
                    if let Some(tool) = self.tools.get_mut(&index) {
                        // An identity is only restated when it is non-empty:
                        // DashScope (Qwen) argument deltas carry `"id": ""`
                        // (documented shape, live 2026-09-03), and an empty
                        // placeholder names nothing, so only a different
                        // NON-EMPTY id or name is a stream that changed
                        // identity. A gateway-minted id yields to nothing:
                        // the caller already holds it.
                        if let Some(repeated_id) = restated_id.filter(|id| !id.is_empty()) {
                            if repeated_id != tool.call_id && !tool.id_synthesized {
                                return Err(malformed(
                                    "OpenAI-compatible stream changed a tool-call ID",
                                ));
                            }
                        }
                        if let Some(repeated_name) = restated_name.filter(|name| !name.is_empty()) {
                            if !tool.started {
                                // The relay opened the entry nameless and names
                                // it now: the call starts here, with whatever
                                // arguments accumulated silently meanwhile.
                                tool.name = repeated_name;
                                tool.started = true;
                                self.answer_surfaced = true;
                                events.push(Event::ToolCallStarted {
                                    custom: false,
                                    index,
                                    call_id: tool.call_id.clone(),
                                    name: tool.name.clone(),
                                    namespace: None,
                                    caller: None,
                                    thought_signature: None,
                                });
                                if !tool.raw_arguments.is_empty() {
                                    events.push(Event::ToolArgumentsDelta {
                                        index,
                                        delta: tool.raw_arguments.clone(),
                                    });
                                }
                            } else if repeated_name != tool.name {
                                return Err(malformed(
                                    "OpenAI-compatible stream changed a tool-call name",
                                ));
                            }
                        }
                    } else {
                        // A null or empty id is a relay that never minted one
                        // (Z.ai GLM via Fireworks/OpenRouter, live 2026-09-05..15):
                        // the gateway mints a stable id so the call is
                        // callable, since the caller pairs its tool result
                        // by this id and nothing else. A null or empty NAME
                        // opens the entry unstarted (no start event yet): a
                        // later frame may name it, and one that never does
                        // and never argues is dropped as a phantom at finish.
                        let (call_id, id_synthesized) = match restated_id {
                            Some(id) if !id.is_empty() => (id, false),
                            _ => (synthesized_call_id(index), true),
                        };
                        let name = restated_name.unwrap_or_default();
                        self.reserve_tool_entry(index)?;
                        let mut tool = ToolAccumulator::new(call_id.clone(), name.clone());
                        tool.id_synthesized = id_synthesized;
                        tool.started = !name.is_empty();
                        if tool.started {
                            self.answer_surfaced = true;
                            events.push(Event::ToolCallStarted {
                                custom: false,
                                index,
                                call_id,
                                name,
                                namespace: None,
                                caller: None,
                                thought_signature: None,
                            });
                        }
                        self.tools.insert(index, tool);
                    }
                    if let Some(fragment) = function.get("arguments") {
                        if !fragment.is_null() {
                            let raw_fragment = match fragment {
                                Value::String(text) => text.clone(),
                                _ => {
                                    return Err(super::super::malformed_tool_call(
                                        "OpenAI-compatible argument delta must be text",
                                    ))
                                }
                            };
                            self.reserve_tool_bytes(raw_fragment.len())?;
                            let tool = self.tools.get_mut(&index).expect("tool just ensured");
                            // Bytes after the argument object closes are
                            // withheld, never relayed: Azure Foundry's
                            // DeepSeek shim streams `{}` then `""` for a
                            // zero-argument call (live 2026-09-10), and a
                            // client that concatenates deltas must end up
                            // with exactly the completed call's bytes.
                            if let Some(delta) = tool.push_arguments(&raw_fragment) {
                                if tool.started {
                                    events.push(Event::ToolArgumentsDelta { index, delta });
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(Value::String(finish)) = choice.get("finish_reason") {
            self.finish_reason = Some(finish.clone());
            if matches!(finish.as_str(), "content_filter" | "safety") && !self.refusal_seen {
                self.refusal_seen = true;
                events.push(Event::RefusalDelta(String::new()));
            }
        }
        Ok(events)
    }

    /// Route one answer-text fragment through the DSML guard (`super::dsml`):
    /// text that cannot be tool-call markup becomes `TextDelta`, a complete
    /// DSML block becomes ordinary tool calls, and markup that does not parse
    /// fails the stream as malformed without ever reaching the caller. That
    /// failure is a malformed tool call like a JSON-argument one: a turn
    /// whose first output it was is retried once (`Failure::malformed_tool_call`),
    /// so a lane with no sibling still gets one redial.
    fn push_content(&mut self, text: &str, events: &mut Vec<Event>) -> Result<(), Failure> {
        let released = self.dsml.push(text).map_err(malformed_tool_call)?;
        self.release_dsml(released, events)
    }

    /// Emit what the DSML guard released, in order.
    fn release_dsml(
        &mut self,
        released: super::dsml::Released,
        events: &mut Vec<Event>,
    ) -> Result<(), Failure> {
        if !released.text.is_empty() {
            self.answer_surfaced = true;
            events.push(Event::TextDelta(released.text));
        }
        if !released.calls.is_empty() {
            self.answer_surfaced = true;
        }
        for call in released.calls {
            let index = self.tools.keys().next_back().map_or(0, |last| last + 1);
            self.reserve_tool_entry(index)?;
            let arguments = Value::Object(call.arguments).to_string();
            self.reserve_tool_bytes(arguments.len())?;
            let call_id = synthesized_call_id(index);
            let mut tool = ToolAccumulator::new(call_id.clone(), call.name.clone());
            tool.id_synthesized = true;
            let delta = tool.push_arguments(&arguments);
            events.push(Event::ToolCallStarted {
                custom: false,
                index,
                call_id,
                name: call.name,
                namespace: None,
                caller: None,
                thought_signature: None,
            });
            if let Some(delta) = delta {
                events.push(Event::ToolArgumentsDelta { index, delta });
            }
            self.tools.insert(index, tool);
        }
        if !released.trailing_text.is_empty() {
            self.answer_surfaced = true;
            events.push(Event::TextDelta(released.trailing_text));
        }
        Ok(())
    }

    /// End the DSML guard with the content: a held `<` that never became
    /// markup is released as text; an open span must parse or fail.
    pub(in crate::dialects) fn finish_dsml(&mut self) -> Result<Vec<Event>, Failure> {
        let mut events = Vec::new();
        if self.dsml.holding() {
            let released = self.dsml.finish().map_err(malformed_tool_call)?;
            self.release_dsml(released, &mut events)?;
        }
        Ok(events)
    }

    /// End the DSML guard on a stream the provider cut off at its output
    /// budget: an open span that cannot parse is dropped rather than failed
    /// (`DsmlGuard::finish_truncated`), so the turn settles Incomplete.
    fn finish_dsml_truncated(&mut self) -> Result<Vec<Event>, Failure> {
        let mut events = Vec::new();
        if self.dsml.holding() {
            let released = self.dsml.finish_truncated();
            self.release_dsml(released, &mut events)?;
        }
        Ok(events)
    }

    /// Emit one reasoning fragment. On a replay route (Fireworks, Hunyuan)
    /// it is the sealed `reasoning_content` carrier; otherwise the plaintext
    /// is display copy only: encoders render it on rungs whose reasoning
    /// display is on, and it never seals a carrier or replays.
    fn push_reasoning_text(&mut self, text: &str, events: &mut Vec<Event>) -> Result<(), Failure> {
        if text.is_empty() {
            return Ok(());
        }
        self.reserve_summary_bytes(text.len())?;
        events.push(match self.reasoning_content_route_sha256.clone() {
            Some(route_sha256) => Event::ReasoningContentDelta {
                route_sha256,
                delta: text.to_string(),
            },
            None => Event::ReasoningTextDelta(text.to_string()),
        });
        Ok(())
    }

    /// Decode a `content` array of typed parts, in order. Mistral answers
    /// this shape whenever the model reasons, streamed and whole alike:
    /// `{"type":"thinking","thinking":[{"type":"text","text":…}]}` parts are
    /// the model's reasoning and surface exactly like a `reasoning` field,
    /// and `{"type":"text","text":…}` parts are the answer, so a chunk that
    /// closes the reasoning and opens the answer keeps both. Other part types
    /// (Mistral's citation `reference` chunks) carry no answer text and are
    /// skipped.
    fn content_part_events(
        &mut self,
        parts: &[Value],
        events: &mut Vec<Event>,
    ) -> Result<(), Failure> {
        for part in parts {
            let part = part
                .as_object()
                .ok_or_else(|| malformed("OpenAI-compatible content part must be an object"))?;
            match part.get("type").and_then(Value::as_str) {
                Some("text") => {
                    let text = wire_text(part.get("text"), "OpenAI-compatible text part")?;
                    if let Some(text) = text.filter(|text| !text.is_empty()) {
                        self.push_content(&text, events)?;
                    }
                }
                Some("thinking") => match part.get("thinking") {
                    None | Some(Value::Null) => {}
                    Some(Value::String(text)) => self.push_reasoning_text(text, events)?,
                    Some(Value::Array(inner)) => {
                        for fragment in inner {
                            let fragment = fragment.as_object().ok_or_else(|| {
                                malformed("OpenAI-compatible thinking part must be an object")
                            })?;
                            if fragment.get("type").and_then(Value::as_str) != Some("text") {
                                continue;
                            }
                            let text =
                                wire_text(fragment.get("text"), "OpenAI-compatible thinking text")?;
                            if let Some(text) = text {
                                self.push_reasoning_text(&text, events)?;
                            }
                        }
                    }
                    Some(_) => {
                        return Err(malformed(
                            "OpenAI-compatible thinking part must be text or an array",
                        ))
                    }
                },
                _ => {}
            }
        }
        Ok(())
    }

    /// End an OpenAI-compatible stream on the finish reason it carried.
    ///
    /// Reached from the `[DONE]` sentinel, or from a clean EOF that arrived
    /// after a `finish_reason` chunk (`openai_compatible_stream_end`): the
    /// finish reason is the provider's declared end of the choice, and both
    /// paths settle it identically.
    fn finish_openai_compatible_stream(&mut self) -> Result<Vec<Event>, Failure> {
        // A tool call cut off by the output budget (finish_reason=length,
        // arguments still an open JSON fragment) is the provider's honest
        // truncation, not a malformed stream: it surfaces as Incomplete
        // with the truncated call dropped, exactly what the caller must
        // act on (raise max_tokens), never as a 502. Live shape: Tencent
        // TokenHub glm-5.3 at max_tokens=32 streamed `{"` + `city` then
        // finished with length (staging, 2026-09-03). Under any other
        // finish a relay may still close a call mid-fragment
        // (finish_open_tools_relay): that cut call is dropped and the turn
        // settles Incomplete too; a syntax error inside the arguments
        // keeps the strict contract and stays malformed.
        let unreported = self.usage.is_none();
        // Answer output the provider reported: completion tokens that are
        // neither reasoning nor a generated image. A natural `stop` that
        // reports this while nothing was surfaced is the upstream dropping its
        // own output (see `answer_surfaced`); such a turn settles Incomplete.
        let reported_answer_tokens = self.usage.as_ref().map_or(0, |usage| {
            usage
                .output_tokens
                .unwrap_or(0)
                .saturating_sub(usage.reasoning_tokens.unwrap_or(0))
                .saturating_sub(usage.image_output_tokens.unwrap_or(0))
        });
        let mut events = if self.finish_reason.as_deref() == Some("length") {
            self.finish_dsml_truncated()?
        } else {
            self.finish_dsml()?
        };
        let finish = self.finish_reason.as_deref();
        let (tool_events, cut_mid_fragment) = if finish == Some("length") {
            (finish_open_tools_truncated(&mut self.tools)?, false)
        } else {
            finish_open_tools_relay(&mut self.tools, finish.unwrap_or("none"))?
        };
        events.extend(tool_events);
        if let Some(usage) = self.usage.take() {
            events.push(Event::Usage(usage));
        }
        if self.refusal_seen || matches!(finish, Some("content_filter" | "safety")) {
            // A `content_filter`/`safety` finish reason names the category;
            // a bare visible-refusal delta names none (Unspecified).
            let reason = match finish {
                Some(code @ ("content_filter" | "safety")) => {
                    crate::stream_errors::refusal_reason(Some(code), None)
                }
                _ => crate::errors::RefusalReason::Unspecified,
            };
            let failure = Failure::refusal(reason);
            // A filter finish with no refusal of the model's own is the
            // provider's content filter (`content_filter`); a visible
            // refusal delta is the model declining and stays as it was.
            let failure = if self.model_refusal_seen {
                failure
            } else {
                crate::content_filter::mark(failure)
            };
            events.push(Event::Failed(failure));
        } else if finish == Some("length") || cut_mid_fragment {
            events.push(Event::Incomplete);
        } else if finish == Some("stop") && unreported && self.output_token_cap.is_some() {
            // A capped `stop` with no usage report is the provider's budget
            // truncation mislabelled: Meta's muse lanes end a stream that hit
            // `max_tokens` with `finish_reason: stop` and no usage frame
            // (2026-10-17), while every natural stop reports usage. Settle it
            // as `length` so the caller sees the cut and the control plane
            // meters the budget instead of an unknown $0.
            self.unreported_stop_read_as_length = true;
            let line = serde_json::json!({
                "event": "unreported_stop_read_as_length",
                "output_token_cap": self.output_token_cap,
            });
            eprintln!("exp-gateway-native: {line}");
            events.push(Event::Incomplete);
        } else if finish == Some("stop")
            && !self.answer_surfaced
            && reported_answer_tokens > EMPTY_OUTPUT_ANSWER_TOKEN_FLOOR
        {
            // A natural `stop` whose usage reports answer tokens the stream
            // never surfaced as content or a tool call: the upstream produced
            // output and then dropped it before our decoder (a provider tool
            // parser that could not convert its own model's markup and emitted
            // nothing in its place, deepseek-v4.1-flash on Novita, 2026-10-27).
            // Settle Incomplete so the caller retries instead of receiving a
            // silent empty success. Reasoning-only stops never reach here
            // (`reported_answer_tokens` nets out reasoning), and image-output
            // turns are excluded too. No content is inspected or logged.
            let line = serde_json::json!({
                "event": "stop_reported_output_never_surfaced",
                "reported_answer_tokens": reported_answer_tokens,
            });
            eprintln!("exp-gateway-native: {line}");
            events.push(Event::Incomplete);
        } else {
            events.push(Event::Completed);
        }
        Ok(events)
    }

    /// Terminal events for an OpenAI-compatible stream that closed cleanly
    /// without the `[DONE]` sentinel but after a `finish_reason` chunk.
    ///
    /// The OpenAI contract ends a choice with its non-null `finish_reason`;
    /// `[DONE]` is the sentinel OpenAI's own server appends afterwards, and
    /// not every compatible server does. Azure AI Foundry's DeepSeek
    /// deployments (DeepSeek-V4-Flash, live 2026-09-15) end a content-filtered
    /// stream with the `finish_reason: "content_filter"` chunk and close the
    /// connection at once, so ~900 refusals a day on that lane were filed as
    /// "provider stream ended without a terminal event" 502s instead of the
    /// refusal the provider declared. A finish reason already seen is a
    /// complete ending: settle it exactly as `[DONE]` would (refusal,
    /// Incomplete, or Completed). Without one, nothing is synthesized and the
    /// stream stays terminal-less for `stream_ended` to fail closed.
    pub(in crate::dialects) fn openai_compatible_stream_end(
        &mut self,
    ) -> Result<Vec<Event>, Failure> {
        if self.finish_reason.is_none() {
            return Ok(Vec::new());
        }
        self.finish_openai_compatible_stream()
    }
}

/// Typed thinking text in a `delta.content` parts array, in wire order (the
/// text the normalizer surfaces as reasoning), and whether a thinking part
/// follows answer text within the same array. Capture alignment only: a
/// malformed part contributes nothing here and fails the decoder instead.
fn typed_thinking(delta: Option<&Value>) -> (String, bool) {
    let mut thinking = String::new();
    let mut answer = false;
    let mut after_answer = false;
    let Some(Value::Array(parts)) = delta.and_then(|delta| delta.get("content")) else {
        return (thinking, after_answer);
    };
    for part in parts {
        let before = thinking.len();
        match part.get("type").and_then(Value::as_str) {
            Some("text") => {
                answer |= part
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty());
            }
            Some("thinking") => match part.get("thinking") {
                Some(Value::String(text)) => thinking.push_str(text),
                Some(Value::Array(inner)) => inner
                    .iter()
                    .filter(|fragment| fragment.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|fragment| fragment.get("text").and_then(Value::as_str))
                    .for_each(|text| thinking.push_str(text)),
                _ => {}
            },
            _ => {}
        }
        after_answer |= answer && thinking.len() > before;
    }
    (thinking, after_answer)
}

#[cfg(test)]
#[path = "compatible_tests.rs"]
mod tests;
