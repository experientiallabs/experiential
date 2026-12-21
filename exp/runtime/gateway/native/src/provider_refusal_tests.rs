use super::*;
use crate::errors::FailureClass;

/// OpenRelay's exact answer on DeepSeek-V4.1-Flash-1017 (live 2026-12-11):
/// HTTP 400, zero tokens.
const OPENRELAY_REJECTED_BODY: &str = concat!(
    "{\"error\":{\"message\":\"the request was rejected by the model\",",
    "\"type\":\"invalid_request_error\"}}"
);

#[test]
fn openrelays_exact_sentence_is_a_provider_refusal() {
    // Under the generic family code too.
    for code in [None, Some("invalid_request_error")] {
        assert!(rejected_by_provider_refusal(
            Dialect::OpenAiCompatible,
            code,
            OPENRELAY_REJECTED_BODY
        )
        .is_some());
    }
    let failure =
        rejected_by_provider_refusal(Dialect::OpenAiCompatible, None, OPENRELAY_REJECTED_BODY)
            .expect("a provider refusal");
    assert_eq!(failure.failure_class, FailureClass::Refusal);
    assert_eq!(failure.refusal_reason, Some(RefusalReason::ContentPolicy));
    assert!(failure.provider_content_filter);
    assert!(!failure.retryable_same_deployment);
}

#[test]
fn every_listed_wording_is_a_provider_refusal() {
    for message in [
        "the request was rejected by the model",
        "The request was rejected by the model.",
        "Request refused by the model",
        "This request was declined by the model",
        "The model refused to answer this request",
        "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.",
        "Content Exists Risk",
        "Input data may contain inappropriate content.",
        "Output data may contain inappropriate content.",
        "The request was rejected because it was considered high risk",
        "Your request was flagged as potentially violating our usage policy.",
        "This prompt violates our usage policies.",
        "Request rejected by moderation",
        "Your input was flagged by the moderation endpoint",
        "The content contains unsafe or sensitive content",
        "Blocked by the provider's safety system",
        "We've limited access to this content for safety reasons.",
        "Guardrail intervened and blocked the request",
    ] {
        assert!(provider_refusal_verdict(None, Some(message)), "{message}");
    }
}

#[test]
fn a_malformed_request_is_never_a_provider_refusal() {
    for message in [
        // Bad JSON and request shape: every rung would answer the same 400.
        "Failed to parse the request body as JSON: expected value at line 1 column 1",
        "We could not parse the JSON body of your request.",
        "Invalid JSON payload received.",
        "messages[1].content: field required",
        "'messages' is a required property",
        "Unrecognized request argument supplied: foo",
        "temperature must be at most 2",
        "max_tokens must be at least 1",
        "Invalid value for 'tool_choice': unknown variant `sometimes`",
        "Unsupported parameter: 'logit_bias' is not supported with this model.",
        // A relay naming a parameter the model rejected is about the shape.
        "parameter 'top_k' was rejected by the model",
        "field `response_format` was rejected by the model",
        // Other classes keep their own rules.
        "Rate limit reached for requests; the request was rejected by the model gateway",
        "Insufficient balance: the request was rejected",
        "Invalid API key: request rejected",
        "The model `deepseek-v9` does not exist",
        "the request does not fit in this model's context window of 393216 tokens",
        "This model's maximum context length is 131072 tokens; your request was rejected by the model",
        // Ordinary sentences with no verdict.
        "string too long",
        "Bad request",
        "the request was rejected",
        "blocked by firewall",
    ] {
        assert!(!provider_refusal_verdict(None, Some(message)), "{message}");
    }
    assert!(!provider_refusal_verdict(None, None));
}

#[test]
fn a_shape_code_vetoes_the_sentence() {
    for code in [
        "invalid_parameter",
        "invalid_value",
        "invalid_json",
        "unsupported_parameter",
        "context_length_exceeded",
        "value_error.missing",
        "rate_limit_exceeded",
    ] {
        assert!(
            !provider_refusal_verdict(Some(code), Some("the request was rejected by the model")),
            "{code}"
        );
    }
    assert!(provider_refusal_verdict(
        Some("invalid_prompt"),
        Some("Invalid prompt: your prompt was flagged as potentially violating our usage policy.")
    ));
}

#[test]
fn only_the_message_field_is_read() {
    // The caller's own text echoed into another field never routes.
    let echoed = concat!(
        "{\"error\":{\"message\":\"Bad request\",\"type\":\"invalid_request_error\",",
        "\"param\":\"the request was rejected by the model\"}}"
    );
    assert!(rejected_by_provider_refusal(Dialect::OpenAiCompatible, None, echoed).is_none());
    assert!(rejected_by_provider_refusal(Dialect::OpenAiCompatible, None, "not json").is_none());
    let anthropic = "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\
                     \"message\":\"Request rejected by moderation\"}}";
    assert!(rejected_by_provider_refusal(Dialect::AnthropicMessages, None, anthropic).is_some());
}

#[test]
fn a_named_cyber_or_cbrn_verdict_keeps_its_own_ladder_rules() {
    let cyber = failure(
        None,
        Some("This request was blocked by our cybersecurity policy and rejected by the model"),
    );
    assert_eq!(cyber.refusal_reason, Some(RefusalReason::CyberPolicy));
    assert!(!cyber.provider_content_filter);
    let cbrn = failure(
        None,
        Some("The request was rejected by the model: biological weapon content"),
    );
    assert_eq!(cbrn.refusal_reason, Some(RefusalReason::Cbrn));
    assert!(!cbrn.provider_content_filter);
}

#[test]
fn a_provider_fault_or_repair_sentence_is_never_a_provider_refusal() {
    for message in [
        "content safety service unavailable",
        "The moderation service timed out; please try again",
        "Internal error in the safety filter",
        "Encrypted content could not be verified; the request was rejected by the model",
        "Invalid thought signature: request rejected by the model",
        "system message must be at the beginning; the request was rejected by the model",
    ] {
        assert!(!provider_refusal_verdict(None, Some(message)), "{message}");
    }
}

#[test]
fn a_short_plain_text_body_is_its_own_message() {
    let plain = rejected_by_provider_refusal(
        Dialect::OpenAiCompatible,
        None,
        "the request was rejected by the model",
    )
    .expect("a plain-text refusal");
    assert!(plain.provider_content_filter);
    // Markup or a long body is never read.
    let html = "<html><body>Bad request. See our Content Policy.</body></html>";
    assert!(rejected_by_provider_refusal(Dialect::OpenAiCompatible, None, html).is_none());
    let long = format!("the request was rejected by the model {}", "x".repeat(400));
    assert!(rejected_by_provider_refusal(Dialect::OpenAiCompatible, None, &long).is_none());
}

#[test]
fn an_aggregators_plain_text_raw_never_routes() {
    // A plain-text raw (an upstream HTML page, an echo) is not an envelope.
    let body = r#"{"error":{"message":"Provider returned error","code":400,
        "metadata":{"raw":"the request was rejected by the model","provider_name":"Relay"}}}"#;
    assert!(rejected_by_provider_refusal(Dialect::OpenAiCompatible, None, body).is_none());
}

#[test]
fn a_moderation_sentence_under_a_numeric_403_frame_is_a_refusal() {
    use crate::errors::RefusalReason;
    use crate::stream_errors::{classify_stream_error, StreamErrorKind};
    // OpenRouter relaying Alibaba's output inspection (live 2026-12-20).
    let message = "Output data may contain inappropriate content.";
    assert_eq!(
        classify_stream_error(Some("403"), Some(message)),
        StreamErrorKind::Refusal(RefusalReason::ContentPolicy)
    );
    assert!(relayed_status_refusal("403", &message.to_ascii_lowercase()));
    // A real credential verdict under the same status keeps its class.
    for message in [
        "Invalid API key provided",
        "Your account is not authorized to access this model",
        "Key blocked by the administrator: authentication failed",
    ] {
        assert_eq!(
            classify_stream_error(Some("403"), Some(message)),
            StreamErrorKind::ProviderAuthentication,
            "{message}"
        );
    }
    assert_eq!(
        classify_stream_error(Some("403"), None),
        StreamErrorKind::ProviderAuthentication
    );
    // Only a credential status is re-read; a throttle keeps its class.
    assert!(!relayed_status_refusal(
        "429",
        "blocked by our content filter"
    ));
}
