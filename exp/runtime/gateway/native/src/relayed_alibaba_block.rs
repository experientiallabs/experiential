//! A relay (OpenRouter) passing on Alibaba Model Studio's data-inspection verdict.
//!
//! Alibaba's AI guardrail blocks a request or an answer with
//! `DataInspectionFailed` / `data_inspection_failed` and one of a few fixed
//! sentences (Model Studio error codes, HTTP 400). OpenRouter relays the
//! verdict to its callers as HTTP 403 with the sentence as the envelope
//! message, and a bare 403 was filed as `provider_authentication`: from
//! 2026-12-19 one organization's content (about 2,400 refusals a day on a
//! platform-funded Qwen lane) read as a credential failure, answered its
//! caller as a retryable 502, and demoted a healthy lane for every other
//! organization. The direct lane already reads the code itself
//! (`DATA_INSPECTION_CODES` in `stream_errors.rs`); this is the relayed form.
//!
//! The match is exact on the envelope's own message and on the status the
//! relay uses, for the sentences Alibaba documents verbatim only, so a
//! longer or quoted sentence, another status, or a real credential failure
//! keeps its class.

use serde_json::Value;

use crate::errors::RefusalReason;

/// The only status the relay sends the verdict under.
const STATUS: &str = "403";

/// The `DataInspectionFailed` sentences Alibaba documents verbatim (Model
/// Studio error codes); the templated "Input xxx data ..." form is not one.
const SENTENCES: &[&str] = &[
    "Input data may contain inappropriate content.",
    "Output data may contain inappropriate content.",
    "Input or output data may contain inappropriate content.",
];

/// The refusal a relayed Alibaba data-inspection verdict names, or `None`
/// when the code and raw envelope message are not exactly one verdict.
pub(crate) fn relayed_alibaba_refusal(
    code: Option<&str>,
    message: Option<&str>,
) -> Option<RefusalReason> {
    (code?.trim() == STATUS && SENTENCES.contains(&message?))
        .then_some(RefusalReason::DataInspection)
}

/// The refusal and raw verdict sentence a relay's HTTP error body names,
/// read from the OpenAI-family envelope only.
pub(crate) fn relayed_alibaba_refusal_body(body: &str) -> Option<(RefusalReason, String)> {
    let value: Value = crate::error_envelope::parse_error_document(body)?;
    let envelope = crate::error_envelope::openai_family_envelope(&value)?;
    let message = envelope.message?;
    let reason = relayed_alibaba_refusal(envelope.code.as_deref(), Some(message))?;
    Some((reason, message.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_documented_sentence_under_403_is_a_data_inspection_refusal() {
        for sentence in SENTENCES {
            assert_eq!(
                relayed_alibaba_refusal(Some("403"), Some(sentence)),
                Some(RefusalReason::DataInspection),
                "{sentence}"
            );
            assert_eq!(
                relayed_alibaba_refusal(Some(" 403 "), Some(sentence)),
                Some(RefusalReason::DataInspection)
            );
        }
    }

    #[test]
    fn only_the_exact_sentence_under_403_is_a_verdict() {
        for (code, message) in [
            ("400", "Output data may contain inappropriate content."),
            ("502", "Output data may contain inappropriate content."),
            ("403", "Output data may contain inappropriate content"),
            ("403", "output data may contain inappropriate content."),
            (
                "403",
                "Error: Output data may contain inappropriate content.",
            ),
            ("403", "Input xxx data may contain inappropriate content."),
            ("403", "No auth credentials found"),
            ("403", "Invalid API key"),
        ] {
            assert_eq!(
                relayed_alibaba_refusal(Some(code), Some(message)),
                None,
                "{code} {message}"
            );
        }
        assert_eq!(relayed_alibaba_refusal(None, Some(SENTENCES[1])), None);
        assert_eq!(relayed_alibaba_refusal(Some("403"), None), None);
    }

    #[test]
    fn the_body_reader_takes_only_the_envelope_message() {
        assert_eq!(
            relayed_alibaba_refusal_body(
                r#"{"error":{"code":403,"message":"Output data may contain inappropriate content."}}"#
            ),
            Some((
                RefusalReason::DataInspection,
                "Output data may contain inappropriate content.".to_string()
            ))
        );
        for body in [
            r#"{"error":{"code":403,"message":"Forbidden","metadata":{"raw":"Output data may contain inappropriate content."}}}"#,
            r#"{"error":{"code":403,"message":"No auth credentials found"},"prompt":"Output data may contain inappropriate content."}"#,
            "Output data may contain inappropriate content.",
        ] {
            assert_eq!(relayed_alibaba_refusal_body(body), None, "{body}");
        }
    }

    /// One provider frame through the normalizer, expecting one failure.
    fn stream_failure(data: &str) -> crate::errors::Failure {
        let mut normalizer =
            crate::dialects::Normalizer::new(crate::dialects::Dialect::OpenAiCompatible);
        let events = normalizer
            .feed(&crate::sse::SseEvent {
                event: None,
                data: data.to_string(),
            })
            .expect("frame decodes");
        let [crate::events::Event::Failed(failure)] = events.as_slice() else {
            panic!("expected one failure for {data}");
        };
        failure.clone()
    }

    #[test]
    fn the_relayed_verdict_is_a_refusal_and_a_real_403_stays_an_auth_failure() {
        use crate::errors::FailureClass;
        // The production envelope (OpenRouter, qwen3.7-flash, 2026-12-23).
        let verdict = r#"{"error":{"code":403,"message":"Output data may contain inappropriate content."},"choices":[{"index":0,"delta":{},"finish_reason":"error"}]}"#;
        let failure = stream_failure(verdict);
        assert_eq!(failure.failure_class, FailureClass::Refusal);
        assert_eq!(failure.refusal_reason, Some(RefusalReason::DataInspection));
        assert!(!failure.retryable_same_deployment && !failure.failover_eligible);
        // A genuine OpenRouter credential failure keeps its class.
        let auth = r#"{"error":{"code":403,"message":"No auth credentials found"},"choices":[{"index":0,"delta":{},"finish_reason":"error"}]}"#;
        assert_eq!(
            stream_failure(auth).failure_class,
            FailureClass::ProviderAuthentication
        );
    }
}
