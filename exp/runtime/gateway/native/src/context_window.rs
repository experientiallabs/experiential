//! A provider's context-window refusal, read off its 4xx error envelope or
//! its in-stream error frame.
//!
//! A context-length 400 keeps the caller's class and sentence, but a lane can
//! serve less than the window the model advertises, so the waterfall may take
//! it once to a rung whose window could fit (python `native_context_window`
//! chooses which). The verdict and the window the provider states ride the
//! failure across the bridge.
//!
//! Providers word the refusal differently, so recognition is a small grammar
//! over the lowercased message rather than one exact sentence: a phrase that
//! names the model's window together with a word saying the request is past
//! it, or a sentence that says the prompt itself is too long. Precision
//! matters as much as recall: a refusal recognised here becomes
//! failover-eligible, so a rate-limit sentence, an output-ceiling
//! (`max_tokens`) error, or an ordinary caller error must never match.

use crate::dialects::Dialect;
use crate::error_envelope::parse_error_document;
use crate::errors::Failure;
use crate::param_attribution::error_message_field;

/// The provider code that is the verdict on its own (OpenAI, Groq, Azure).
const CONTEXT_LENGTH_EXCEEDED_CODE: &str = "context_length_exceeded";

/// Phrases that name the window a model (or a lane) serves.
const WINDOW_TERMS: &[&str] = &[
    "context window",
    "context length",
    "context_length",
    "context limit",
    "context size",
    "maximum context",
    "max context",
];

/// Words that say the request is past a named window ("exceeds", "does not
/// fit", "is longer than", "maximum context length is").
const OVERFLOW_WORDS: &[&str] = &[
    "exceed",
    "too long",
    "too large",
    "too many",
    "fit",
    "longer than",
    "larger than",
    "greater than",
    "more than",
    "maximum",
    "limit",
    "overflow",
];

/// Sentences that say the prompt itself is too long without naming the
/// window (Anthropic "prompt is too long", Bedrock "Input is too long for
/// requested model", xAI "maximum prompt length is", TGI "`inputs` must have
/// less than N tokens").
const PROMPT_OVERFLOW_PHRASES: &[&str] = &[
    "prompt is too long",
    "prompt too long",
    "input is too long",
    "input too long",
    "too many input tokens",
    "maximum prompt length",
    "`inputs` must have less than",
    "`inputs` tokens + `max_new_tokens`",
];

/// Pairs that together say the prompt is past a token maximum (Gemini "the
/// input token count (N) exceeds the maximum number of tokens allowed (M)",
/// Cohere "too many tokens: total number of tokens in the prompt cannot
/// exceed N"). Each half alone is too common to decide.
const PROMPT_OVERFLOW_PAIRS: &[(&str, &str)] = &[
    ("input token count", "exceed"),
    ("prompt length", "exceed"),
    ("input length", "exceed"),
    ("too many tokens", "prompt"),
    ("too many tokens", "input"),
    ("too many tokens", "messages"),
    ("maximum number of tokens", "input"),
    ("maximum number of tokens", "prompt"),
];

/// Words that tie a sentence to the prompt (as opposed to the output budget).
const PROMPT_TERMS: &[&str] = &["prompt", "input", "messages"];

/// Words of an output-ceiling verdict ("max_tokens is too large", "the
/// maximum allowed number of output tokens"). A sentence naming only these,
/// with nothing about the prompt, is the caller's ceiling, which a wider
/// window does not change.
const OUTPUT_CAP_TERMS: &[&str] = &[
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "max_new_tokens",
    "max tokens",
    "output token",
    "completion token",
    "maximum output",
    "max output",
];

/// Words of a throughput window (tokens per minute, a rate limit, a quota):
/// never a context-window verdict, whatever else the sentence says.
const RATE_LIMIT_TERMS: &[&str] = &[
    "rate limit",
    "rate_limit",
    "ratelimit",
    "per minute",
    "per min",
    "per second",
    "per hour",
    "per day",
    "tokens per",
    "tpm",
    "rpm",
    "quota",
    "throttl",
    "try again in",
];

/// Phrases after which a sentence states the window ("maximum context
/// length is 16384", "context window of 393216 tokens", "context length
/// (4096 tokens)", "maximum number of tokens allowed (1048576)").
const LIMIT_PREFIXES: &[&str] = &[
    "maximum context length",
    "maximum context window",
    "maximum prompt length",
    "maximum number of tokens allowed",
    "context window",
    "context length",
    "context size",
];

/// Phrases a stated window precedes (Mistral "too large for model with
/// 131072 maximum context length").
const LIMIT_SUFFIXES: &[&str] = &[" maximum context length", " tokens maximum context"];

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

/// Whether a lowercased provider message says the request is longer than
/// the window this lane serves. A throughput sentence never is, and neither
/// is one about the output ceiling alone.
pub(crate) fn names_context_window_overflow(message: &str) -> bool {
    if contains_any(message, RATE_LIMIT_TERMS) {
        return false;
    }
    let about_prompt = contains_any(message, PROMPT_TERMS);
    if !about_prompt && contains_any(message, OUTPUT_CAP_TERMS) {
        return false;
    }
    (contains_any(message, WINDOW_TERMS) && contains_any(message, OVERFLOW_WORDS))
        || contains_any(message, PROMPT_OVERFLOW_PHRASES)
        || PROMPT_OVERFLOW_PAIRS
            .iter()
            .any(|(first, second)| message.contains(first) && message.contains(second))
}

/// Whether a provider's code or (any-case) message is a context-window
/// verdict, and the window it states. `None` when it is not one.
pub(crate) fn context_window_verdict(
    code: Option<&str>,
    message: Option<&str>,
) -> Option<Option<u32>> {
    let message = message.map(str::to_ascii_lowercase);
    let named = message
        .as_deref()
        .is_some_and(names_context_window_overflow);
    if !named && code != Some(CONTEXT_LENGTH_EXCEEDED_CODE) {
        return None;
    }
    Some(message.as_deref().and_then(stated_context_window))
}

/// Whether a 4xx body is the provider's context-window verdict: its code is
/// `context_length_exceeded`, or its message says so
/// ([`names_context_window_overflow`]). `Some(limit)` carries the window the
/// sentence states (`None` when it names none). Only the dialect's message
/// field is read, so request text echoed elsewhere cannot change routing.
pub(crate) fn rejected_context_window(
    dialect: Dialect,
    code: Option<&str>,
    body: &str,
) -> Option<Option<u32>> {
    let document = parse_error_document(body);
    let message = document
        .as_ref()
        .and_then(|value| error_message_field(dialect, value));
    context_window_verdict(code, message)
}

/// The leading integer of `text` (digits and thousands separators only).
fn leading_number(text: &str) -> Option<u32> {
    let digits: String = text
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == ',')
        .filter(char::is_ascii_digit)
        .collect();
    digits.parse::<u32>().ok().filter(|limit| *limit > 0)
}

/// The integer that ends `text` (digits and thousands separators only).
fn trailing_number(text: &str) -> Option<u32> {
    let reversed: String = text
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit() || *c == ',')
        .filter(char::is_ascii_digit)
        .collect();
    let digits: String = reversed.chars().rev().collect();
    digits.parse::<u32>().ok().filter(|limit| *limit > 0)
}

/// The number right after a limit phrase, past a separator ("is", "of",
/// ":", "(", "=").
fn number_after_phrase(rest: &str) -> Option<u32> {
    let rest = rest.trim_start_matches([' ', '(', ':', '=']);
    let rest = rest
        .strip_prefix("is ")
        .or_else(|| rest.strip_prefix("of "))
        .unwrap_or(rest)
        .trim_start_matches([' ', '(', ':']);
    leading_number(rest)
}

/// The window a lowercased context-length sentence states ("maximum context
/// length is 16384 tokens", "context window of 393216 tokens", "131072
/// maximum context length", "> 200000 maximum"), or `None` when it states
/// none the grammar recognises. `None` is safe: the control plane then bars
/// on the window the failed rung advertises.
pub(crate) fn stated_context_window(message: &str) -> Option<u32> {
    let after = LIMIT_PREFIXES.iter().find_map(|prefix| {
        message
            .match_indices(prefix)
            .find_map(|(start, _)| number_after_phrase(&message[start + prefix.len()..]))
    });
    after
        .or_else(|| {
            LIMIT_SUFFIXES.iter().find_map(|suffix| {
                let end = message.find(suffix)?;
                trailing_number(message[..end].trim_end())
            })
        })
        // Anthropic's "N tokens > M maximum" and "N + R > M": the window
        // follows the comparison.
        .or_else(|| {
            let start = message.find("> ")? + 2;
            leading_number(&message[start..])
        })
}

/// Mark `failure` as a context-window refusal: failover-eligible, never
/// redialed (the same rung refuses the same request again).
pub(crate) fn mark(mut failure: Failure, limit_tokens: Option<u32>) -> Failure {
    failure.context_window_rejected = true;
    failure.context_window_limit_tokens = limit_tokens;
    failure.failover_eligible = true;
    failure.retryable_same_deployment = false;
    failure
}

#[cfg(test)]
#[path = "context_window_tests.rs"]
mod tests;
