//! A provider refusing a request in words, with no content-policy code.
//!
//! Some lanes answer a content or moderation verdict with an ordinary 4xx
//! (or an in-stream error frame) whose only signal is the sentence: OpenRelay
//! answers `400 "the request was rejected by the model"` with zero tokens on
//! DeepSeek-V4.1-Flash prompts other providers serve (live 2026-12-11). Read
//! as a caller error, that sentence would end the request with its 400 on the
//! first rung although later rungs serve it.
//!
//! Such a verdict is the provider's own (its moderation layer, its relay, its
//! deployment), not the caller's request: another provider serving the same
//! model may apply none. Recognised here, it is filed as the provider
//! content-filter refusal a typed `content_filter` code already is
//! (`content_filter`), so the waterfall may take it ONCE per request, before
//! anything reached the caller, to an untried rung of ANOTHER provider
//! (python `native_content_filter`), and the successor attempt records
//! `fallback_reason = provider_refusal`. Only a route with no such rung
//! surfaces the refusal, still a 400.
//!
//! Recognition is a small closed vocabulary over the lowercased message
//! field, and precision matters as much as recall: a refusal recognised here
//! fans one request out to a second provider, so a sentence about the
//! request's shape (bad JSON, a parameter, a field, a schema), a throughput
//! or account sentence, a context-window overflow, or a missing model must
//! never match. A genuinely malformed request stays one 400.

use crate::dialects::Dialect;
use crate::error_envelope::parse_error_document;
use crate::errors::{Failure, RefusalReason};
use crate::param_attribution::error_message_field;
use serde_json::Value;

/// Sentences that say the model (as the provider serves it) rejected the
/// request outright, with no reason given: OpenRelay's "the request was
/// rejected by the model" and its close relatives.
const MODEL_REJECTION_PHRASES: &[&str] = &[
    "rejected by the model",
    "refused by the model",
    "declined by the model",
    "blocked by the model",
    "the model refused",
    "the model declined",
    "the model rejected the request",
    "model refused to process",
];

/// Sentences that name a provider's content or moderation verdict on the
/// request or its output.
const MODERATION_PHRASES: &[&str] = &[
    // Azure OpenAI / Foundry without the typed code: "The response was
    // filtered due to the prompt triggering Azure OpenAI's content
    // management policy."
    "content filter",
    "content_filter",
    "content filtering",
    "filtered due to the prompt",
    "content management policy",
    "content policy",
    "content safety",
    // DeepSeek's own API: "Content Exists Risk".
    "content exists risk",
    // "Input data may contain inappropriate content."
    "inappropriate content",
    "sensitive content",
    "unsafe content",
    "prohibited content",
    "harmful content",
    // Moonshot: "The request was rejected because it was considered high
    // risk".
    "considered high risk",
    // OpenAI: "Your request was flagged as potentially violating our usage
    // policy".
    "flagged as potentially",
    "flagged by our",
    "safety system",
    "safety filter",
    "safety policy",
    "for safety reasons",
    "guardrail intervened",
];

/// A word naming moderation, paired with a verdict word below ("rejected by
/// moderation", "flagged by the moderation endpoint", "violates our usage
/// policies").
const MODERATION_TERMS: &[&str] = &["moderation", "usage polic", "acceptable use"];
const VERDICT_WORDS: &[&str] = &["reject", "refus", "block", "flag", "violat", "denied"];

/// Vocabulary that marks a sentence about the request's SHAPE: a caller
/// error every rung would answer the same, so it never fails over.
const MALFORMED_TERMS: &[&str] = &[
    "json",
    "parse",
    "parsing",
    "deserializ",
    "decod",
    "schema",
    "parameter",
    "argument",
    "field",
    "must be",
    "must not",
    "is required",
    "missing",
    "unknown variant",
    "unrecognized",
    "unsupported",
    "not supported",
    "invalid value",
    "invalid type",
    "invalid format",
    "expected",
    "out of range",
    "messages[",
    "max_tokens",
    "temperature",
    "top_p",
    // A replayed-reasoning, thought-signature or tool-pairing verdict, or a
    // serving stack's chat-template limit, has its own repair or failover.
    "encrypted",
    "signature",
    "tool_use",
    "tool_result",
    "system message",
];

/// Throughput, account, credential and catalog sentences: each has its own
/// class and its own rules.
const OTHER_CLASS_TERMS: &[&str] = &[
    "rate limit",
    "rate-limit",
    "too many requests",
    "per minute",
    "quota",
    "throttl",
    "try again in",
    "overloaded",
    "capacity",
    "balance",
    "billing",
    "insufficient",
    "api key",
    "api_key",
    "authenticat",
    "unauthori",
    "credential",
    "does not exist",
    "not found",
    "no such model",
    // A provider fault that merely names its moderation service ("content
    // safety service unavailable") keeps its retryable class.
    "unavailable",
    "temporar",
    "timed out",
    "timeout",
    "internal error",
    "internal server",
    "try again",
];

/// Provider codes that name the request's shape (or another class): a
/// sentence under one of them is never read as a refusal.
const SHAPE_CODES: &[&str] = &[
    "invalid_value",
    "invalid_params",
    "invalid_parameter",
    "invalid_argument",
    "invalid_type",
    "invalid_json",
    "json_invalid",
    "missing_required_parameter",
    "unknown_parameter",
    "unsupported_parameter",
    "unsupported_value",
    "string_above_max_length",
    "out_of_range",
    "context_length_exceeded",
    "model_not_found",
    "rate_limit_exceeded",
    "insufficient_quota",
];

/// The longest plain-text (non-JSON) error body read as a sentence.
const PLAIN_TEXT_MAX_BYTES: usize = 300;

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

/// Whether a lowercased provider message is a provider's refusal of the
/// request: a model-rejection or moderation sentence, with nothing about the
/// request's shape, throughput, account, model, or context window.
pub(crate) fn names_provider_refusal(message: &str) -> bool {
    if contains_any(message, MALFORMED_TERMS)
        || contains_any(message, OTHER_CLASS_TERMS)
        || crate::context_window::names_context_window_overflow(message)
    {
        return false;
    }
    contains_any(message, MODEL_REJECTION_PHRASES)
        || contains_any(message, MODERATION_PHRASES)
        || (contains_any(message, MODERATION_TERMS) && contains_any(message, VERDICT_WORDS))
}

/// Whether an in-stream error frame whose code is a credential STATUS (`401`
/// or `403`) is really a worded moderation verdict. OpenRouter relays
/// Alibaba's output inspection as `{"code": 403, "message": "Output data may
/// contain inappropriate content."}`; read by its number alone it was filed
/// `provider_authentication` (994 such settles for one tenant on 2026-12-20),
/// which named a healthy house key as revoked and counted toward the lane
/// failure demotion. The sentence guards of [`names_provider_refusal`]
/// (credential, quota, throttle and request-shape words) keep a real
/// credential verdict in its class.
pub(crate) fn relayed_status_refusal(code: &str, lowercased_message: &str) -> bool {
    matches!(code, "401" | "403") && names_provider_refusal(lowercased_message)
}

/// Whether an upstream code alone rules out a worded refusal: a code naming
/// the request's shape or another class, or a typed refusal code (decided by
/// its own rules).
pub(crate) fn code_vetoes(code: Option<&str>) -> bool {
    // A typed refusal code is decided by its own rules (`content_filter`):
    // a generic `refusal` code never marks a provider filter from its words.
    crate::stream_errors::is_refusal_code(code)
        || code.is_some_and(|code| {
            let code = code.trim().to_ascii_lowercase();
            SHAPE_CODES.contains(&code.as_str()) || crate::stream_errors::is_validation_code(&code)
        })
}

/// Whether a provider's code and (any-case) message are a worded refusal.
/// A code that names the request's shape or another class, or a typed
/// refusal code, vetoes it.
pub(crate) fn provider_refusal_verdict(code: Option<&str>, message: Option<&str>) -> bool {
    !code_vetoes(code)
        && message.is_some_and(|text| names_provider_refusal(&text.to_ascii_lowercase()))
}

/// Whether an embedded upstream error document names a caller parameter.
fn names_parameter(document: Option<&Value>) -> bool {
    document
        .and_then(crate::error_envelope::openai_family_envelope)
        .is_some_and(|envelope| envelope.param.is_some())
}

/// Whether a relay's decode-failure sentence embeds an upstream error that
/// names a caller parameter (`param`): that error is the caller's, whatever
/// its words, on the 4xx and the stream path alike.
pub(crate) fn decode_wrapper_names_parameter(message: &str) -> bool {
    let marker = crate::rejection_shapes::DECODE_FAILURE_RAW_MARKER;
    let embedded = message
        .find(marker)
        .and_then(|start| parse_error_document(&message[start + marker.len()..]));
    names_parameter(embedded.as_ref())
}

/// The facts of the upstream envelope behind an aggregator's generic
/// "Provider returned error" (`error.metadata.raw`).
pub(crate) struct AggregatorUpstream {
    /// The upstream's own code, which replaces the aggregator's.
    pub(crate) code: Option<String>,
    /// Whether the upstream names a caller parameter (`param`).
    pub(crate) parameter: bool,
}

/// The upstream envelope behind an aggregator's error object, or `None` when
/// its `metadata.raw` is not a JSON document: a plain-text raw (an HTML page,
/// an echo of the request) is never read as a refusal. The upstream's own
/// code and parameter decide, as they would on a direct 4xx.
pub(crate) fn aggregator_upstream(error: &Value) -> Option<AggregatorUpstream> {
    let parsed = match error.get("metadata")?.get("raw")? {
        Value::String(text) => parse_error_document(text)?,
        object @ Value::Object(_) => object.clone(),
        _ => return None,
    };
    Some(AggregatorUpstream {
        code: crate::error_envelope::openai_family_envelope(&parsed)
            .and_then(|envelope| envelope.code),
        parameter: names_parameter(Some(&parsed)),
    })
}

/// The refusal a 4xx body's worded provider verdict files ([`failure`]), or
/// `None` when the body is not one. Only the dialect's message field is
/// read, so request text echoed elsewhere in the body cannot change routing.
/// A relay's wrapper is read past: a decode-failure sentence's embedded
/// upstream error (`relayed_decode_failure`), or an aggregator's generic
/// "Provider returned error" over the upstream body in `metadata.raw`
/// (`upstream_relayed_message`). The wrapper's own words never veto the
/// upstream verdict.
pub(crate) fn rejected_by_provider_refusal(
    dialect: Dialect,
    code: Option<&str>,
    body: &str,
) -> Option<Failure> {
    let Some(document) = parse_error_document(body) else {
        // A short plain-text body (a relay answering text/plain) is its own
        // message; markup or a long body is never read.
        let text = body.trim();
        let plain = !text.is_empty() && text.len() <= PLAIN_TEXT_MAX_BYTES;
        let plain = plain && !text.contains(['<', '{']);
        return plain
            .then(|| provider_refusal_verdict(code, Some(text)).then(|| failure(code, Some(text))))
            .flatten();
    };
    let message = error_message_field(dialect, &document)?;
    let verdict = |code: Option<&str>, text: &str| {
        provider_refusal_verdict(code, Some(text)).then(|| failure(code, Some(text)))
    };
    if let Some((upstream_code, sentence)) =
        crate::rejection_shapes::relayed_decode_failure(message)
    {
        // The embedded upstream error's own parameter vetoes it, as on a
        // direct 4xx (a truncated document names none).
        if decode_wrapper_names_parameter(message) {
            return None;
        }
        return verdict(upstream_code.as_deref().or(code), &sentence);
    }
    if let Some(error) = document.get("error") {
        if let Some(sentence) = crate::rejection_shapes::upstream_relayed_message(error, message) {
            let upstream = aggregator_upstream(error)?;
            // A wrapped typed refusal code takes the typed-code rules first,
            // whatever `param` it names (Azure's filter sets `param: prompt`):
            // the refusal, marked the provider's filter only for content policy.
            if crate::stream_errors::is_refusal_code(upstream.code.as_deref()) {
                let code = upstream.code.as_deref();
                let typed = Failure::refusal(crate::stream_errors::refusal_reason(code, None));
                return Some(if crate::content_filter::is_content_policy_code(code) {
                    crate::content_filter::mark(typed)
                } else {
                    typed
                });
            }
            // Only then does a named caller parameter veto the worded verdict.
            if upstream.parameter {
                return None;
            }
            return verdict(upstream.code.as_deref().or(code), &sentence);
        }
    }
    verdict(code, message)
}

/// The refusal a worded provider verdict files: its bounded category read
/// from the code and sentence, a sentence naming none (OpenRelay's) taken as
/// the provider's content policy. A content-policy refusal is marked the
/// provider's filter (`content_filter::mark`); a cyber or CBRN verdict keeps
/// its own ladder rules, as it does under a typed code.
pub(crate) fn failure(code: Option<&str>, message: Option<&str>) -> Failure {
    let reason = match crate::stream_errors::refusal_reason(code, message) {
        RefusalReason::Unspecified => RefusalReason::ContentPolicy,
        reason => reason,
    };
    crate::content_filter::mark(Failure::refusal(reason))
}

#[cfg(test)]
#[path = "provider_refusal_tests.rs"]
mod tests;
