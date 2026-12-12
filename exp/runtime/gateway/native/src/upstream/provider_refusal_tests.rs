//! A provider's worded refusal on a 4xx, directly or inside a relay's
//! wrapper, files the provider filter refusal; a malformed request keeps its
//! single caller 400.

use super::tests::open_against_body;
use super::*;
use crate::errors::RefusalReason;

/// Whether `failure` is the provider filter refusal a worded verdict files.
fn is_provider_refusal(failure: &Failure) -> bool {
    failure.failure_class == FailureClass::Refusal
        && failure.refusal_reason == Some(RefusalReason::ContentPolicy)
        && failure.provider_content_filter
        && !failure.retryable_same_deployment
}

#[tokio::test]
async fn openrelays_exact_400_is_a_provider_refusal() {
    let failure = open_against_body(
        "400 Bad Request",
        "{\"error\":{\"message\":\"the request was rejected by the model\",\
         \"type\":\"invalid_request_error\"}}",
        "m",
    )
    .await;
    assert!(is_provider_refusal(&failure), "{failure:?}");
    assert_eq!(failure.public_error().status_code, 400);
    assert_eq!(failure.public_error().code, "refusal");
    assert_eq!(
        failure.provider_detail.as_deref(),
        Some("the request was rejected by the model")
    );
}

#[tokio::test]
async fn a_wrapped_upstream_refusal_is_read_past_the_wrapper() {
    // A relay whose decoder choked on the upstream error: the wrapper names
    // `decode` and `json`, the upstream sentence is the refusal.
    let decode_wrapper = open_against_body(
        "400 Bad Request",
        "{\"error\":{\"message\":\"failed to decode error response: json: cannot unmarshal \
         number into Go struct field ResponseError.error.code of type string, raw: \
         {\\\"error\\\":{\\\"code\\\":0,\\\"message\\\":\\\"the request was rejected by the \
         model\\\"}} trace_id: t1\"}}",
        "m",
    )
    .await;
    assert!(is_provider_refusal(&decode_wrapper), "{decode_wrapper:?}");
    // An aggregator's generic sentence over the upstream raw body.
    let aggregator = open_against_body(
        "400 Bad Request",
        r#"{"error":{"message":"Provider returned error","code":400,
            "metadata":{"raw":"{\"error\":{\"message\":\"the request was rejected by the model\"}}",
            "provider_name":"Relay"}}}"#,
        "m",
    )
    .await;
    assert!(is_provider_refusal(&aggregator), "{aggregator:?}");
}

#[tokio::test]
async fn a_malformed_request_stays_the_callers_400() {
    for body in [
        "{\"error\":{\"message\":\"Failed to parse the request body as JSON: expected value \
         at line 1 column 1\",\"type\":\"invalid_request_error\"}}",
        "{\"error\":{\"message\":\"parameter 'top_k' was rejected by the model\",\
         \"type\":\"invalid_request_error\",\"param\":\"top_k\"}}",
        "{\"error\":{\"message\":\"the request was rejected by the model\",\
         \"code\":\"invalid_json\"}}",
    ] {
        let failure = open_against_body("400 Bad Request", body, "m").await;
        assert_eq!(
            failure.failure_class,
            FailureClass::InvalidRequest,
            "{body}"
        );
        assert!(!failure.provider_content_filter, "{body}");
        assert!(!failure.failover_eligible, "{body}");
    }
}
