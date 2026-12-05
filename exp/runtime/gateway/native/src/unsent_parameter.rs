//! A provider's unknown-argument verdict on a parameter the gateway never sent.
//!
//! An OpenAI-family lane answers a client-error status whose sentence says it
//! received an argument it does not know ("Unknown parameter: 'x'.",
//! "Unrecognized request argument supplied: x"). When the named path does not
//! exist in the payload the gateway dialed, the argument was added between the
//! gateway and the model: a reseller relay that rewrites the request for a
//! vLLM-style backend (`stream_options.continuous_usage_stats`) and then
//! forwards it to an origin that refuses the extension. The caller cannot fix
//! that by changing the request, so the verdict is the lane's: it keeps the
//! caller's class and sentence but fails over like a lane limitation, and the
//! parameter is not attributed to the caller.
//!
//! Only the unknown-argument sentence decides. A verdict naming a missing or
//! invalid parameter the payload lacks ("Missing required parameter:
//! 'messages[1].content'") describes the caller's own request and is never
//! read here. The path comes from the sentence when it names one, else from the
//! envelope's `param`, and must pass the strict path grammar.

use serde_json::Value;

use crate::dialects::Dialect;
use crate::error_envelope::{openai_family_envelope, parse_error_document};
use crate::param_attribution::{unknown_argument_name, valid_parameter_path};

/// Whether a client-error `body` rejects, as unknown, a parameter path that
/// is absent from the `payload` the gateway sent (see the module docs).
pub fn rejected_unsent_parameter(dialect: Dialect, payload: &Value, body: &str) -> bool {
    if !matches!(
        dialect,
        Dialect::OpenAiCompatible | Dialect::OpenAiResponses
    ) {
        return false;
    }
    let Some(value) = parse_error_document(body) else {
        return false;
    };
    let Some(envelope) = openai_family_envelope(&value) else {
        return false;
    };
    let Some(named) = envelope.message.and_then(unknown_argument_name) else {
        return false;
    };
    let path = if valid_parameter_path(&named) {
        named
    } else {
        match envelope.param {
            Some(param) if valid_parameter_path(&param) => param,
            _ => return false,
        }
    };
    !payload_has_path(payload, &path)
}

/// Whether `path` (`a.b[2].c`, already grammar-checked) resolves to a value in
/// `payload`. Object keys and array indexes are followed exactly.
fn payload_has_path(payload: &Value, path: &str) -> bool {
    let mut node = payload;
    for segment in path.split('.') {
        let (key, indexes) = segment
            .split_once('[')
            .map_or((segment, ""), |(key, rest)| (key, rest));
        let Some(child) = node.get(key) else {
            return false;
        };
        node = child;
        for index in indexes.split('[').filter(|part| !part.is_empty()) {
            let Some(position) = index
                .trim_end_matches(']')
                .parse::<usize>()
                .ok()
                .and_then(|position| node.get(position))
            else {
                return false;
            };
            node = position;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The body a reseller relay answered for an extension it added itself.
    const RELAY_ADDED: &str = "{\"code\":400,\"message\":\"Unknown parameter: \
        'stream_options.continuous_usage_stats'. trace_id: 9f3c2b7a1d4e\",\
        \"type\":\"invalid_request_error\"}";

    /// The chat payload the gateway dials on a compatible rung.
    fn dialed() -> Value {
        serde_json::json!({
            "model": "gpt-4.1",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": {"include_usage": true},
            "tools": [{"type": "function", "function": {"name": "f"}}],
        })
    }

    #[test]
    fn an_unknown_parameter_the_gateway_never_sent_is_the_lanes() {
        assert!(rejected_unsent_parameter(
            Dialect::OpenAiCompatible,
            &dialed(),
            RELAY_ADDED
        ));
        assert!(rejected_unsent_parameter(
            Dialect::OpenAiResponses,
            &dialed(),
            RELAY_ADDED
        ));
    }

    #[test]
    fn an_unknown_parameter_the_gateway_sent_stays_the_callers() {
        let mut payload = dialed();
        payload["stream_options"]["continuous_usage_stats"] = Value::Bool(true);
        assert!(!rejected_unsent_parameter(
            Dialect::OpenAiCompatible,
            &payload,
            RELAY_ADDED
        ));
    }

    #[test]
    fn the_documented_envelope_and_indexed_paths_resolve() {
        let sent = "{\"error\":{\"message\":\"Unknown parameter: 'tools[0].function.name'.\",\
            \"type\":\"invalid_request_error\",\"param\":\"tools[0].function.name\",\
            \"code\":\"unknown_parameter\"}}";
        assert!(!rejected_unsent_parameter(
            Dialect::OpenAiCompatible,
            &dialed(),
            sent
        ));
        let unsent = sent.replace("tools[0]", "tools[3]");
        assert!(rejected_unsent_parameter(
            Dialect::OpenAiCompatible,
            &dialed(),
            &unsent
        ));
        let argument = "{\"error\":{\"message\":\
            \"Unrecognized request argument supplied: top_k\",\"type\":\"invalid_request_error\"}}";
        assert!(rejected_unsent_parameter(
            Dialect::OpenAiCompatible,
            &dialed(),
            argument
        ));
    }

    #[test]
    fn a_param_backs_a_sentence_whose_name_is_not_a_path() {
        let body = "{\"error\":{\"message\":\"Unknown parameter: the continuous usage flag.\",\
            \"param\":\"stream_options.continuous_usage_stats\"}}";
        assert!(rejected_unsent_parameter(
            Dialect::OpenAiCompatible,
            &dialed(),
            body
        ));
    }

    #[test]
    fn other_verdicts_and_dialects_are_never_read() {
        // A missing parameter the payload lacks is the caller's own request.
        let missing = "{\"error\":{\"message\":\
            \"Missing required parameter: 'messages[1].content'.\",\
            \"param\":\"messages[1].content\"}}";
        assert!(!rejected_unsent_parameter(
            Dialect::OpenAiCompatible,
            &dialed(),
            missing
        ));
        let invalid =
            "{\"error\":{\"message\":\"Invalid value for 'top_k'.\",\"param\":\"top_k\"}}";
        assert!(!rejected_unsent_parameter(
            Dialect::OpenAiCompatible,
            &dialed(),
            invalid
        ));
        assert!(!rejected_unsent_parameter(
            Dialect::AnthropicMessages,
            &dialed(),
            RELAY_ADDED
        ));
        assert!(!rejected_unsent_parameter(
            Dialect::OpenAiCompatible,
            &dialed(),
            "not json"
        ));
        let prose = "{\"error\":{\"message\":\"Unknown parameter: see the docs for details.\"}}";
        assert!(!rejected_unsent_parameter(
            Dialect::OpenAiCompatible,
            &dialed(),
            prose
        ));
    }
}
