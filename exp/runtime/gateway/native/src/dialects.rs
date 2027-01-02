//! Wire registry, frame decoding, and normalization of Python-built upstream payloads.
//! Provider frame mappings live in submodules as `Normalizer` methods.

mod anthropic;
mod bedrock;
mod deferred_tools;
mod relay_finish;
mod retention;
mod stream_end;
pub(in crate::dialects) use relay_finish::{
    complete_streamed_tool_or_drop_cut, drop_cut_call, finish_open_tools_relay,
};
mod gemini;
mod openai;
mod responses_logprobs;
pub(crate) use responses_logprobs::{json_retained_bytes, records_retained_bytes};

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::errors::{Failure, FailureClass};
use crate::events::{
    require_json_object_text, simplified_event, Event, ProviderOutputItemKind, ToolAccumulator,
    Usage,
};
use crate::eventstream::EventStreamDecoder;
use crate::sse::{SseDecoder, SseEvent};

/// The upstream dialects the native engine speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    OpenAiResponses,
    AnthropicMessages,
    OpenAiCompatible,
    GeminiGenerateContent,
    BedrockConverseStream,
    TypesafeSystemone,
}

impl Dialect {
    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "openai_responses" => Some(Dialect::OpenAiResponses),
            "anthropic_messages" => Some(Dialect::AnthropicMessages),
            "openai_compatible" => Some(Dialect::OpenAiCompatible),
            "gemini_generate_content" => Some(Dialect::GeminiGenerateContent),
            "bedrock_converse_stream" => Some(Dialect::BedrockConverseStream),
            "typesafe_systemone" => Some(Dialect::TypesafeSystemone),
            _ => None,
        }
    }
}

/// Dialect-selected incremental frame decoder over provider response bytes.
/// SSE dialects reuse the shared SSE decoder; Bedrock decodes the AWS binary
/// event-stream framing into the same frame shape.
pub enum FrameDecoder {
    Sse(SseDecoder),
    EventStream(EventStreamDecoder),
    Unsupported,
}

impl FrameDecoder {
    pub fn new(dialect: Dialect) -> Self {
        match dialect {
            Dialect::BedrockConverseStream => FrameDecoder::EventStream(EventStreamDecoder::new()),
            Dialect::TypesafeSystemone => FrameDecoder::Unsupported,
            Dialect::OpenAiResponses
            | Dialect::AnthropicMessages
            | Dialect::OpenAiCompatible
            | Dialect::GeminiGenerateContent => FrameDecoder::Sse(SseDecoder::new()),
        }
    }

    /// Feed one network chunk, returning every complete frame it closes.
    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<SseEvent>, String> {
        match self {
            FrameDecoder::Sse(decoder) => decoder.feed(chunk),
            FrameDecoder::EventStream(decoder) => decoder.feed(chunk),
            FrameDecoder::Unsupported => Err("decision models do not stream".to_string()),
        }
    }

    /// Close the stream, recovering or rejecting trailing partial frames.
    pub fn finish(&mut self) -> Result<Option<SseEvent>, String> {
        match self {
            FrameDecoder::Sse(decoder) => decoder.finish(),
            FrameDecoder::EventStream(decoder) => decoder.finish(),
            FrameDecoder::Unsupported => Err("decision models do not stream".to_string()),
        }
    }
}

/// Aggregate per-request ceiling on retained provider output, mirroring the
/// Python engine's 64 MiB bounded-aggregation limit.
pub const MAXIMUM_RETAINED_OUTPUT_BYTES: usize = 64 * 1024 * 1024;

/// Aggregate ceiling on provider-indexed state retained while normalizing a
/// stream. Byte accounting alone cannot bound empty reasoning fragments or
/// tool starts with many distinct provider-controlled indices.
pub const MAXIMUM_RETAINED_PROVIDER_ENTRIES: usize = 4_096;

/// The sanitized message that marks an aggregate output overflow; the HTTP
/// layer maps it to the shared `provider_output_too_large` public error.
pub const OUTPUT_OVERFLOW_MESSAGE: &str = "provider output exceeded the gateway response limit";

fn malformed(message: &str) -> Failure {
    // A malformed provider response mirrors `ProviderResponseError`: never a
    // same-deployment redial, but a later certified deployment may serve it.
    Failure::new(FailureClass::MalformedResponse, message).with_retry(false, true)
}

/// A streamed client tool call that never became one valid call: malformed,
/// but marked so the waterfall may take it once while nothing reached the
/// caller (`Failure::malformed_tool_call`).
pub(crate) fn malformed_tool_call(message: &str) -> Failure {
    malformed(message).with_malformed_tool_call(true)
}

impl Failure {
    /// Mark (or keep marking) a malformed streamed tool call.
    pub fn with_malformed_tool_call(mut self, malformed_tool_call: bool) -> Self {
        self.malformed_tool_call = malformed_tool_call;
        self
    }

    /// Mark a Gemini `MALFORMED_FUNCTION_CALL` finish (`validated_tools`).
    pub fn with_validated_tool_redial(mut self, validated_tool_redial: bool) -> Self {
        self.validated_tool_redial = validated_tool_redial;
        self
    }

    /// Mark a Gemini `MALFORMED_FUNCTION_CALL` finish (`errors::broken_tool_call`).
    pub fn with_malformed_function_call(mut self, malformed_function_call: bool) -> Self {
        self.malformed_function_call = malformed_function_call;
        self
    }
}

/// One provider-supplied discriminator (an item or event type) reduced to a
/// token safe to embed in a malformed-stream reason. The reason crosses into
/// the operator log at the failure boundary, so anything but a short
/// identifier-shaped token is replaced rather than relayed: the next unknown
/// wire shape must be diagnosable from logs without ever logging payload.
fn bounded_wire_token(candidate: &str) -> String {
    let identifier = !candidate.is_empty()
        && candidate.len() <= 64
        && candidate
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
    if identifier {
        candidate.to_string()
    } else {
        "non-identifier".to_string()
    }
}

fn refusal_failure() -> Failure {
    Failure::new(FailureClass::Refusal, "provider refused the request")
}

/// Longest provider-declared error detail retained for the ledger, matching
/// the python `GatewayFailure.provider_detail` bound.
const MAXIMUM_STREAM_ERROR_DETAIL_CHARS: usize = 240;

/// Reduce one provider-declared stream error to a bounded single-line detail.
///
/// A provider that opens the stream and then declares its own failure names
/// the mechanism only inside that frame; dropping it left every such kill an
/// undiagnosable "provider stream failed" (2026-09-05: gpt-6-astra streams
/// dying ~120ms post-dispatch with the reason discarded). The code reduces
/// to an identifier-shaped token; the message reduces to one bounded line
/// (cut at the first control character, whitespace collapsed) and is then
/// held to the same identifier screen the caller-facing attribution path
/// uses, so a sentence naming request-specific or infrastructure handles
/// drops while its code token survives. The detail is attached only to
/// failure classes that never relay `provider_detail` to callers (the
/// stream-failure family), so it reaches the ledger and alert samples
/// without widening the caller-facing sanitization boundary.
/// `request_words` are label-shaped values the dispatched payload itself
/// carried (its model id): a provider sentence naming the model unquoted is
/// caller-known, not infrastructure, and must not drop the whole line.
fn provider_error_detail(
    code: Option<&str>,
    message: Option<&str>,
    request_words: &[&str],
) -> Option<String> {
    let code = code
        .filter(|value| !value.is_empty())
        .map(bounded_wire_token);
    let line = message.and_then(|message| {
        let cut: String = message
            .chars()
            .take_while(|character| !character.is_control())
            .collect();
        let collapsed = cut.split_whitespace().collect::<Vec<_>>().join(" ");
        // Provider-side handles are masked, never dropped with the sentence.
        (!collapsed.is_empty())
            .then(|| crate::param_attribution::bounded_masked_line(&collapsed, request_words))
    });
    let detail = match (code, line) {
        (None, None) => return None,
        (Some(code), None) => code,
        (None, Some(line)) => line,
        (Some(code), Some(line)) => format!("{code}: {line}"),
    };
    Some(
        detail
            .chars()
            .take(MAXIMUM_STREAM_ERROR_DETAIL_CHARS)
            .collect(),
    )
}

/// Emit the structured operator line naming one provider-declared failure.
fn log_provider_declared_failure(dialect: &str, detail: &str) {
    let line = serde_json::json!({
        "event": "provider_declared_failure",
        "dialect": dialect,
        "detail": detail,
    });
    eprintln!("exp-gateway-native: {line}");
}

impl Normalizer {
    /// Label-shaped words the dispatched payload itself carried (its model
    /// id), so a provider sentence naming them is not dropped as infrastructure.
    pub fn set_request_words<I, S>(&mut self, words: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.request_words = words.into_iter().map(Into::into).collect();
    }

    /// Select the rung's Chat Completions cache-write accounting: when set,
    /// reported cache writes are a subset of reported cache reads (see
    /// `OpenAiUsageAccumulator`). Only a Chat Completions normalizer honours
    /// it; every other dialect keeps disjoint cache accounting.
    pub fn set_cache_writes_within_reads(&mut self, writes_within_reads: bool) {
        self.openai_usage.set_writes_within_reads(
            writes_within_reads && self.dialect == Dialect::OpenAiCompatible,
        );
    }

    /// Read the provider's own per-request charge from usage (OpenRouter's
    /// `usage.cost`, see `provider_cost.rs`). Only the OpenAI-shaped wires
    /// OpenRouter serves (Chat Completions and Responses) honour it.
    pub fn set_provider_reported_cost(&mut self, reported: bool) {
        self.openai_usage.set_provider_reported_cost(
            reported
                && matches!(
                    self.dialect,
                    Dialect::OpenAiCompatible | Dialect::OpenAiResponses
                ),
        );
    }

    /// Record that this rung asked OpenAI for 12-hour cache writes, so writes
    /// reported without their lifetime split bill at 12 hours. Only a
    /// Responses normalizer honours it: no other wire carries the lifetime.
    pub fn set_twelve_hour_cache_writes(&mut self, requested: bool) {
        self.openai_usage.set_twelve_hour_writes_requested(
            requested && self.dialect == Dialect::OpenAiResponses,
        );
    }

    /// Report reads of the cache this attempt just created as cache writes.
    /// Only the Gemini usage observer honours it.
    pub fn set_gemini_cache_writes(&mut self, written: Option<u64>) {
        self.gemini_cache_writes =
            written.filter(|_| self.dialect == Dialect::GeminiGenerateContent);
    }

    /// Read each frame's Gemini response from the Cloud Code Assist
    /// envelope's top-level `response` object (an Antigravity plan rung).
    /// Only a Gemini normalizer honours it.
    pub fn set_code_assist_envelope(&mut self, enveloped: bool) {
        self.code_assist_envelope = enveloped && self.dialect == Dialect::GeminiGenerateContent;
    }

    /// Whether the latest normalized meter replaces earlier ones instead of
    /// merging by maximum. OpenAI accumulators already coalesce raw reports;
    /// normalized counts can decrease when reasoning evidence becomes decisive
    /// or cache writes move tokens out of the overlapping read leg.
    pub(crate) fn meter_replaces_earlier(&self) -> bool {
        matches!(
            self.dialect,
            Dialect::OpenAiCompatible | Dialect::OpenAiResponses
        )
    }

    /// Classify a provider failure and retain bounded detail; exact relay verdicts
    /// require the raw envelope sentence, never a metadata-derived replacement.
    fn provider_stream_failure(
        &self,
        dialect: &str,
        code: Option<&str>,
        raw_message: Option<&str>,
        relayed_message: Option<&str>,
        parameter: Option<&str>,
    ) -> Failure {
        let words: Vec<&str> = self.request_words.iter().map(String::as_str).collect();
        let message = relayed_message.or(raw_message);
        let parameter = parameter.or_else(|| {
            message
                .filter(|text| crate::provider_refusal::decode_wrapper_names_parameter(text))
                .map(|_| "embedded")
        });
        let unwrapped = message.and_then(crate::rejection_shapes::relayed_decode_failure);
        let (code, message): (Option<&str>, Option<&str>) = match &unwrapped {
            Some((upstream_code, upstream_sentence)) => (
                upstream_code.as_deref().or(code),
                Some(upstream_sentence.as_str()),
            ),
            None => (code, message),
        };
        let detail = provider_error_detail(code, message, &words);
        if let Some(detail) = &detail {
            log_provider_declared_failure(dialect, detail);
        }
        let kind = crate::stream_errors::classify_stream_error_with_raw_message(
            code,
            message,
            raw_message,
        );
        // A Responses relay that refuses replayed encrypted reasoning INSIDE
        // the stream (200, then `response.failed`) carries the same repair
        // mark as the pre-stream 4xx, so the waterfall can strip and re-dial.
        // Gemini refusing a replayed thought signature in a stream frame takes
        // the same repair (`thought_signature_repair`).
        let encrypted_reasoning_rejected = (dialect == "openai_responses"
            && crate::rejection_shapes::refuses_encrypted_reasoning(code, message))
            || (dialect == crate::thought_signature_repair::GEMINI_DIALECT
                && message.is_some_and(crate::thought_signature_repair::refuses_thought_signature));
        // A typed content-policy code (or a relayed provider verdict) is the
        // provider's filter; a refusal read only from the sentence (save the
        // worded verdicts `provider_refusal` lists, below), or one ending a
        // turn the model already refused in its own words, is not.
        let typed_verdict = !self.model_refusal_seen
            && (crate::content_filter::is_content_policy_code(code)
                || crate::relayed_refusal::relayed_refusal(code, raw_message).is_some());
        let failure = crate::stream_errors::stream_failure(kind, detail)
            .with_encrypted_reasoning_rejected(encrypted_reasoning_rejected);
        // A context-window refusal inside the stream (a relay that answers
        // 200, then an error frame) takes the same one-shot move to a wider
        // rung as the pre-stream 4xx (`context_window`), read from the same
        // error message field.
        let failure = match (
            kind,
            crate::context_window::context_window_verdict(code, message),
        ) {
            (crate::stream_errors::StreamErrorKind::InvalidRequest, Some(limit)) => {
                crate::context_window::mark(failure, limit)
            }
            _ => failure,
        };
        if typed_verdict {
            return crate::content_filter::mark(failure);
        }
        // A worded provider refusal in an error frame (a relay answering 200,
        // then "the request was rejected by the model") is the same verdict
        // as the pre-stream 4xx (`provider_refusal`), unless the model
        // already refused in its own words this turn. Only a frame the
        // classifier filed as a caller error, a provider fault or a
        // sentence-read refusal is re-read, with the 4xx path's guards: a
        // typed refusal code keeps its own verdict (`provider_refusal_verdict`),
        // and a frame naming a caller parameter (`param`), a context window or a replayed-reasoning repair
        // keeps its class, as does a throttle, quota, credential or
        // missing-model frame.
        let rereadable = matches!(
            kind,
            crate::stream_errors::StreamErrorKind::InvalidRequest
                | crate::stream_errors::StreamErrorKind::ProviderInternal
                | crate::stream_errors::StreamErrorKind::Refusal(_)
        );
        if rereadable
            && !self.model_refusal_seen
            && !failure.context_window_rejected
            && !failure.encrypted_reasoning_rejected
            && parameter.is_none()
            && crate::provider_refusal::provider_refusal_verdict(code, message)
        {
            return crate::provider_refusal::failure(code, message)
                .with_provider_detail(failure.provider_detail);
        }
        failure
    }
}

fn parse_object(data: &str) -> Result<Map<String, Value>, Failure> {
    match serde_json::from_str::<Value>(data) {
        Ok(Value::Object(object)) => Ok(object),
        Ok(_) => Err(malformed("provider stream event must be a JSON object")),
        Err(error) => {
            // The frame bytes are never logged, hashed, or otherwise derived
            // from (a frame is provider payload, and even an unkeyed digest
            // of low-entropy content invites dictionary guessing): the size
            // and serde's positional description (token category and
            // line/column, never input bytes) name the parse failure and
            // correlate identical malformed frames across requests.
            let line = serde_json::json!({
                "event": "malformed_stream_frame",
                "bytes": data.len(),
                "reason": error.to_string(),
            });
            eprintln!("exp-gateway-native: {line}");
            Err(malformed(&format!(
                "provider stream event is not valid JSON: {error} ({} bytes)",
                data.len()
            )))
        }
    }
}

fn optional_text(object: &Map<String, Value>, key: &str, label: &str) -> Result<String, Failure> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err(malformed(&format!("{label} must be text"))),
    }
}

/// Complete one streamed tool call, defaulting a zero-argument call to `{}`.
///
/// Providers legally stream no argument fragments (or a single empty one)
/// for a call whose input is empty, so completion seeds the canonical empty
/// object and emits the seeding fragment first, keeping every downstream
/// byte verification consistent with what was streamed.
fn complete_streamed_tool(
    index: u32,
    tool: &mut ToolAccumulator,
    events: &mut Vec<Event>,
) -> Result<(), Failure> {
    if relay_finish::drop_phantom_tool(tool) {
        return Ok(());
    }
    tool.completed = true;
    // Only JSON function calls need the empty-object seed; custom (freeform)
    // input is legitimately empty text.
    if tool.raw_arguments.is_empty() && !tool.custom {
        tool.raw_arguments.push_str("{}");
        events.push(if tool.server {
            Event::ServerToolArgumentsDelta {
                index,
                delta: "{}".to_string(),
            }
        } else {
            Event::ToolArgumentsDelta {
                index,
                delta: "{}".to_string(),
            }
        });
    }
    let call = tool.complete().map_err(|message| {
        // The offending bytes are never logged, hashed, or otherwise derived
        // from (tool arguments are model output and can carry tenant
        // content, and even an unkeyed digest of low-entropy arguments
        // invites dictionary guessing): the operator line carries only the
        // tool name, the size, and the parse reason, which together
        // correlate identical unparsable shapes across requests.
        let bytes = tool.raw_arguments.len() + tool.withheld_tail.len();
        let line = serde_json::json!({
            "event": "malformed_tool_arguments",
            "name": bounded_wire_token(&tool.name),
            "bytes": bytes,
            "reason": message,
        });
        eprintln!("exp-gateway-native: {line}");
        malformed_tool_call(&format!("{message} ({bytes} bytes)"))
    })?;
    events.push(if tool.server {
        Event::ServerToolUseCompleted { index, call }
    } else {
        Event::ToolCallCompleted { index, call }
    });
    Ok(())
}

/// Complete one streamed tool call the provider itself marked truncated.
///
/// A call whose accumulated arguments still parse as a JSON object completes
/// normally; one left empty or mid-fragment by the output budget is DROPPED (marked
/// completed without a `ToolCallCompleted`), because the provider never
/// finished it and the caller's remedy is a larger budget, not a retry of a
/// "malformed" provider. Only a provider-declared truncation (a Chat
/// `finish_reason == "length"` terminal, or a Responses function item whose
/// own status is `incomplete`) may use this; every other completion keeps the
/// strict object contract.
fn complete_streamed_tool_truncated(
    index: u32,
    tool: &mut ToolAccumulator,
    events: &mut Vec<Event>,
) -> Result<(), Failure> {
    let parses = tool.custom || require_json_object_text(&tool.raw_arguments).is_ok();
    if parses {
        complete_streamed_tool(index, tool, events)
    } else {
        tool.completed = true;
        Ok(())
    }
}

fn finish_open_tools(tools: &mut BTreeMap<u32, ToolAccumulator>) -> Result<Vec<Event>, Failure> {
    let mut events = Vec::new();
    for (index, tool) in tools.iter_mut() {
        if !tool.completed {
            complete_streamed_tool(*index, tool, &mut events)?;
        }
    }
    Ok(events)
}

/// Finish open tools on a stream the provider cut off at its output budget,
/// applying the truncated-call contract of [`complete_streamed_tool_truncated`].
fn finish_open_tools_truncated(
    tools: &mut BTreeMap<u32, ToolAccumulator>,
) -> Result<Vec<Event>, Failure> {
    let mut events = Vec::new();
    for (index, tool) in tools.iter_mut() {
        if !tool.completed {
            complete_streamed_tool_truncated(*index, tool, &mut events)?;
        }
    }
    Ok(events)
}

/// One open OpenAI Responses hosted-tool output item, bound by exact
/// provider identity and carrying its last-seen verbatim JSON so a stream
/// whose terminal arrives before the item's `done` can still close it.
struct OpenAiHostedItem {
    item_type: String,
    item_id: String,
    item: String,
}

/// Incremental normalizer of one upstream SSE stream into gateway events.
pub struct Normalizer {
    dialect: Dialect,
    tools: BTreeMap<u32, ToolAccumulator>,
    refusal_seen: bool,
    /// The model declined in its own words (a Chat `refusal` delta), as
    /// distinct from a provider filter finish (`content_filter`).
    model_refusal_seen: bool,
    terminal: bool,
    // Whether any gateway-visible output token (content, reasoning, or a tool
    // call) has been emitted. A clean stream close after content but without a
    // terminal frame can then finish normally instead of failing malformed.
    emitted_output: bool,
    accumulated_tool_bytes: usize,
    accumulated_image_bytes: usize,
    accumulated_summary_bytes: usize,
    reasoning_summaries: BTreeMap<(u32, u32), String>,
    openai_output_items: BTreeMap<u32, (ProviderOutputItemKind, Option<String>)>,
    openai_hosted_items: BTreeMap<u32, OpenAiHostedItem>,
    openai_completed_output_items: BTreeSet<u32>,
    // Completed `web_search_call` items whose action is a search: OpenAI
    // bills each one per call beside the tokens (stamped on the usage).
    openai_web_search_calls: u64,
    // Anthropic accumulation.
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    cache_read: u64,
    cache_write: Option<u64>,
    cache_write_1h: Option<u64>,
    stop_reason: Option<String>,
    // OpenAI-compatible and Gemini accumulation.
    usage: Option<Usage>,
    openai_usage: crate::events::OpenAiUsageAccumulator,
    finish_reason: Option<String>,
    // Gemini accumulation: whole function calls arrive in one part, so the
    // provider supplies no tool index; assignment order mirrors the python
    // mapper's local counter.
    gemini_tool_index: u32,
    gemini: gemini::StreamState,
    // Tokens this attempt's own automatic Google cache create wrote; reported
    // cache reads up to this count settle as writes read back in the same call.
    gemini_cache_writes: Option<u64>,
    // Frames arrive nested in the Cloud Code Assist envelope (`response`).
    code_assist_envelope: bool,
    // Fireworks-only route identity authorizing reasoning_content capture.
    reasoning_content_route_sha256: Option<String>,
    // Caller-known label words (the dispatched model id) exempt from the
    // provider-identifier screen on stream-error detail.
    request_words: Vec<String>,
    // A tool call whose arguments failed to parse at its block stop, held
    // until the stop reason arrives (Anthropic `message_delta`, Bedrock
    // `messageStop` both follow the block): a budget truncation drops the
    // call and ends Incomplete; any other ending surfaces this failure.
    deferred_tool_failure: Option<Failure>,
    // Bedrock removes finished blocks from `tools`; only empty stopped blocks
    // stay pending until the final reason authorizes completion or truncation.
    bedrock_empty_stopped_tools: BTreeSet<u32>,
    anthropic_stopped_tools: BTreeSet<u32>,
    // A call the provider cut mid-fragment was dropped under an ending that
    // did not declare truncation; the terminal then settles Incomplete.
    dropped_cut_call: bool,
    // The upstream an aggregator named as serving this stream: OpenRouter
    // stamps `provider` on every Chat Completions chunk once the request
    // opted into its response metadata. First non-empty value wins; a label
    // only (bounded, printable ASCII), never content.
    upstream_provider: Option<String>,
    pub(crate) service_tier: crate::service_tier::ServiceTierObservation,
    chat_logprobs: crate::capture::logprobs::ChatProbabilities,
    responses_logprobs: bool,
    // This stream's share of the worker-wide retained-output budget.
    retained: crate::retained::RetainedLease,
    // The caller's output cap. On a capped request an OpenAI-compatible
    // `stop` that arrived with no usage report is read as `length`
    // (`finish_openai_compatible_stream`), and the flag records that reading.
    output_token_cap: Option<u64>,
    unreported_stop_read_as_length: bool,
    // OpenAI-compatible content held back while it could be DSML markup.
    dsml: openai::dsml::DsmlGuard,
    // Whether a caller-visible ANSWER (content text or a started tool call,
    // not reasoning of either carrier) has been surfaced on an
    // OpenAI-compatible stream. A natural `stop` that reported answer output
    // tokens while this stayed false is the upstream dropping its own output
    // (a provider tool parser that swallowed markup it could not convert,
    // deepseek-v4.1-flash on Novita, 2026-10-27): it settles Incomplete, not a
    // silent empty Completed.
    answer_surfaced: bool,
}

/// Longest upstream label kept from a stream (mirrors the python settlement bound).
pub const UPSTREAM_PROVIDER_MAX_CHARS: usize = 128;

impl Normalizer {
    pub fn new(dialect: Dialect) -> Self {
        Self::new_with_reasoning_content_route(dialect, None)
    }

    pub fn new_with_reasoning_content_route(
        dialect: Dialect,
        reasoning_content_route_sha256: Option<String>,
    ) -> Self {
        Self {
            dialect,
            tools: BTreeMap::new(),
            refusal_seen: false,
            model_refusal_seen: false,
            terminal: false,
            emitted_output: false,
            accumulated_tool_bytes: 0,
            accumulated_image_bytes: 0,
            accumulated_summary_bytes: 0,
            reasoning_summaries: BTreeMap::new(),
            openai_output_items: BTreeMap::new(),
            openai_hosted_items: BTreeMap::new(),
            openai_completed_output_items: BTreeSet::new(),
            openai_web_search_calls: 0,
            input_tokens: None,
            output_tokens: None,
            cache_read: 0,
            cache_write: None,
            cache_write_1h: None,
            stop_reason: None,
            usage: None,
            openai_usage: crate::events::OpenAiUsageAccumulator::default(),
            finish_reason: None,
            gemini_tool_index: 0,
            gemini: gemini::StreamState::default(),
            gemini_cache_writes: None,
            code_assist_envelope: false,
            reasoning_content_route_sha256,
            request_words: Vec::new(),
            deferred_tool_failure: None,
            bedrock_empty_stopped_tools: BTreeSet::new(),
            anthropic_stopped_tools: BTreeSet::new(),
            dropped_cut_call: false,
            upstream_provider: None,
            service_tier: crate::service_tier::ServiceTierObservation::default(),
            chat_logprobs: Default::default(),
            responses_logprobs: false,
            retained: crate::retained::RetainedLease::default(),
            output_token_cap: None,
            unreported_stop_read_as_length: false,
            dsml: Default::default(),
            answer_surfaced: false,
        }
    }

    pub fn enable_responses_logprobs(&mut self, enabled: bool) {
        self.responses_logprobs = enabled;
    }

    pub fn enable_chat_logprobs(&mut self, enabled: bool) {
        self.chat_logprobs = crate::capture::logprobs::ChatProbabilities::requested(enabled);
    }

    /// Carry the caller's output cap into terminal classification.
    pub fn set_output_token_cap(&mut self, cap: Option<u64>) {
        self.output_token_cap = cap;
    }

    /// Whether this stream's terminal is a usage-less `stop` read as `length`.
    pub(crate) fn unreported_stop_read_as_length(&self) -> bool {
        self.unreported_stop_read_as_length
    }

    /// The upstream an aggregator named as serving this stream, if any chunk said.
    pub fn upstream_provider(&self) -> Option<&str> {
        self.upstream_provider.as_deref()
    }

    /// Latest decoded provider meters, including reports held until terminal.
    /// The relay snapshots these before waiting for another provider frame so
    /// cancellation retains usage that has not yet become an outward event.
    pub(crate) fn observed_usage(&self) -> Option<&Usage> {
        self.usage.as_ref()
    }

    /// Keep the first upstream label a chunk names; garbage (empty, over-long,
    /// or non-printable-ASCII) is ignored rather than recorded.
    pub(in crate::dialects) fn note_upstream_provider(&mut self, label: &str) {
        if self.upstream_provider.is_some() {
            return;
        }
        let trimmed = label.trim();
        if trimmed.is_empty()
            || trimmed.len() > UPSTREAM_PROVIDER_MAX_CHARS
            || !trimmed.bytes().all(|byte| (0x20..0x7f).contains(&byte))
        {
            return;
        }
        self.upstream_provider = Some(trimmed.to_string());
    }

    /// Reserve one provider-indexed state entry across tools and summaries.
    fn reserve_provider_entry(&self, exists: bool) -> Result<(), Failure> {
        if !exists
            && self
                .tools
                .len()
                .saturating_add(self.reasoning_summaries.len())
                .saturating_add(self.openai_output_items.len())
                .saturating_add(self.openai_hosted_items.len())
                >= MAXIMUM_RETAINED_PROVIDER_ENTRIES
        {
            return Err(Failure::new(
                FailureClass::ProviderInternal,
                OUTPUT_OVERFLOW_MESSAGE,
            ));
        }
        Ok(())
    }

    /// Reserve a new tool-call accumulator when this index is not retained.
    fn reserve_tool_entry(&self, index: u32) -> Result<(), Failure> {
        self.reserve_provider_entry(self.tools.contains_key(&index))
    }

    /// Reserve a new reasoning-summary accumulator when this key is not retained.
    fn reserve_summary_entry(&self, key: (u32, u32)) -> Result<(), Failure> {
        self.reserve_provider_entry(self.reasoning_summaries.contains_key(&key))
    }

    /// Bind one OpenAI provider output index to exactly one bounded identity.
    fn bind_openai_output_item(
        &mut self,
        output_index: u32,
        kind: ProviderOutputItemKind,
        item_id: Option<String>,
    ) -> Result<bool, Failure> {
        if self.openai_hosted_items.contains_key(&output_index) {
            return Err(malformed(
                "OpenAI output item changed identity or type during streaming",
            ));
        }
        if let Some(existing) = self.openai_output_items.get(&output_index) {
            return if existing == &(kind, item_id) {
                Ok(false)
            } else {
                Err(malformed(
                    "OpenAI output item changed identity or type during streaming",
                ))
            };
        }
        self.reserve_provider_entry(false)?;
        self.openai_output_items
            .insert(output_index, (kind, item_id));
        Ok(true)
    }

    /// Whether a terminal event already ended the stream.
    pub fn saw_terminal(&self) -> bool {
        self.terminal
    }

    /// Fail if the stream ended without ever producing a terminal event.
    pub fn stream_ended(&self) -> Result<(), Failure> {
        if self.terminal {
            return Ok(());
        }
        Err(Failure::new(
            FailureClass::MalformedResponse,
            "provider stream ended without a terminal event",
        ))
    }

    /// Feed one decoded SSE frame; a terminal event ends the stream.
    pub fn feed(&mut self, frame: &SseEvent) -> Result<Vec<Event>, Failure> {
        if self.terminal {
            return Ok(Vec::new());
        }
        let previous_usage = if self.meter_replaces_earlier() {
            None
        } else {
            self.usage.clone()
        };
        let result = match self.dialect {
            Dialect::OpenAiResponses => self.feed_openai_responses(frame),
            Dialect::AnthropicMessages => self.feed_anthropic(frame),
            Dialect::OpenAiCompatible => self.feed_openai_compatible(frame),
            Dialect::GeminiGenerateContent => self.feed_gemini(frame),
            Dialect::BedrockConverseStream => self.feed_bedrock(frame),
            Dialect::TypesafeSystemone => {
                Err(malformed("decision models do not serve chat streams"))
            }
        };
        let mut observed = previous_usage;
        for usage in self.usage.iter() {
            observed
                .get_or_insert_with(Usage::default)
                .merge_observed(usage);
        }
        // A later malformed field must not discard meters already decoded in
        // this frame or an earlier one. Preserve them before propagating error.
        self.usage = observed.clone();
        let mut events = result?;
        for event in &mut events {
            if let Event::Usage(usage) = event {
                let merged = observed.get_or_insert_with(Usage::default);
                merged.merge_observed(usage);
                *usage = merged.clone();
            }
        }
        self.usage = observed;
        // Display-only reasoning is held privately until real output, so it
        // must not turn a mid-reasoning abnormal end into a settled
        // `Incomplete`: that turn still fails over as terminal-less.
        if events
            .iter()
            .any(|event| event.is_output_token() && !matches!(event, Event::ReasoningTextDelta(_)))
        {
            self.emitted_output = true;
        }
        if events.iter().any(Event::is_terminal) {
            self.terminal = true;
        }
        Ok(events)
    }
}

/// Drain one raw provider byte stream through the dialect's frame decoder and
/// normalizer, mirroring the server's collection order, and return simplified
/// canonical events plus the failure that ended the stream (when one did).
/// Shared by the parity-fixture entry point and the golden-fixture tests so
/// exactly one drive loop mirrors the server.
pub fn drain_stream_fixture(dialect: Dialect, chunks: &[Vec<u8>]) -> (Vec<Value>, Option<Failure>) {
    drain_stream_fixture_with(Normalizer::new(dialect), dialect, chunks)
}

/// [`drain_stream_fixture`] through a caller-configured normalizer (a rung
/// flag such as the Code Assist envelope set on it first).
pub(crate) fn drain_stream_fixture_with(
    mut normalizer: Normalizer,
    dialect: Dialect,
    chunks: &[Vec<u8>],
) -> (Vec<Value>, Option<Failure>) {
    let mut decoder = FrameDecoder::new(dialect);
    let mut simplified = Vec::new();
    for chunk in chunks {
        let frames = match decoder.feed(chunk) {
            Ok(frames) => frames,
            Err(message) => {
                return recover_or_report(&mut normalizer, simplified, malformed(&message))
            }
        };
        for frame in frames {
            match normalizer.feed(&frame) {
                Ok(events) => simplified.extend(events.iter().map(simplified_event)),
                Err(failure) => return recover_or_report(&mut normalizer, simplified, failure),
            }
            if normalizer.saw_terminal() {
                return (simplified, None);
            }
        }
    }
    match decoder.finish() {
        Ok(Some(frame)) => match normalizer.feed(&frame) {
            Ok(events) => simplified.extend(events.iter().map(simplified_event)),
            Err(failure) => return recover_or_report(&mut normalizer, simplified, failure),
        },
        Ok(None) => {}
        Err(message) => return recover_or_report(&mut normalizer, simplified, malformed(&message)),
    }
    if normalizer.saw_terminal() {
        return (simplified, None);
    }
    // A clean stream close after content, with no terminal frame, completes
    // normally (mirroring the relay's EOF handling) instead of failing closed.
    let synthesized = match normalizer.on_stream_end() {
        Ok(events) => events,
        Err(failure) => return recover_or_report(&mut normalizer, simplified, failure),
    };
    if !synthesized.is_empty() {
        simplified.extend(synthesized.iter().map(simplified_event));
        return (simplified, None);
    }
    match normalizer.stream_ended() {
        Ok(()) => (simplified, None),
        Err(failure) => (simplified, Some(failure)),
    }
}

/// Mirror the relay's abnormal-end handling for the fixture drive loop: route a
/// terminating failure through `recover_abnormal_end`, appending any recovered
/// terminal to the collected events, and report the (possibly reclassified)
/// failure when recovery does not apply. Keeps the fixture drain a faithful
/// mirror of `UpstreamRelay::next_event`.
fn recover_or_report(
    normalizer: &mut Normalizer,
    mut simplified: Vec<Value>,
    failure: Failure,
) -> (Vec<Value>, Option<Failure>) {
    match normalizer.recover_abnormal_end(failure) {
        Ok(events) => {
            simplified.extend(events.iter().map(simplified_event));
            (simplified, None)
        }
        Err(failure) => (simplified, Some(failure)),
    }
}

#[cfg(test)]
#[path = "dialects/recover_abnormal_end_tests.rs"]
mod recover_abnormal_end_tests;

#[cfg(test)]
#[path = "dialects/stream_error_detail_tests.rs"]
mod stream_error_detail_tests;
