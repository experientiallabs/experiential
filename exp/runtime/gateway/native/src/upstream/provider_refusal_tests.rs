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

#[tokio::test]
async fn an_aggregators_wrapped_upstream_code_and_parameter_decide() {
    for raw in [
        // The upstream's shape code vetoes the sentence.
        r#"{\"error\":{\"code\":\"invalid_parameter\",\"message\":\"the request was rejected by the model\"}}"#,
        // The upstream's named parameter vetoes it.
        r#"{\"error\":{\"param\":\"temperature\",\"message\":\"the request was rejected by the model\"}}"#,
        // A typed generic `refusal` code keeps its own unmarked verdict.
        r#"{\"error\":{\"code\":\"refusal\",\"message\":\"the request was rejected by the model\"}}"#,
    ] {
        let body = format!(
            r#"{{"error":{{"message":"Provider returned error","code":400,"metadata":{{"raw":"{raw}","provider_name":"Relay"}}}}}}"#
        );
        let failure = open_against_body("400 Bad Request", &body, "m").await;
        assert!(!failure.provider_content_filter, "{raw}: {failure:?}");
    }
}

#[tokio::test]
async fn a_decode_wrapper_over_a_worded_filter_sentence_is_marked() {
    let failure = open_against_body(
        "400 Bad Request",
        "{\"error\":{\"message\":\"failed to decode error response: json: cannot unmarshal \
         number into Go struct field ResponseError.error.code of type string, raw: \
         {\\\"error\\\":{\\\"code\\\":0,\\\"message\\\":\\\"Your input was blocked by \
         the content filter.\\\"}} trace_id: t2\"}}",
        "m",
    )
    .await;
    assert!(is_provider_refusal(&failure), "{failure:?}");
}

#[tokio::test]
async fn a_decode_wrappers_embedded_parameter_vetoes_the_refusal() {
    let failure = open_against_body(
        "400 Bad Request",
        "{\"error\":{\"message\":\"failed to decode error response: json: cannot unmarshal \
         number into Go struct field ResponseError.error.code of type string, raw: \
         {\\\"error\\\":{\\\"code\\\":0,\\\"param\\\":\\\"temperature\\\",\
         \\\"message\\\":\\\"the request was rejected by the model\\\"}} trace_id: t3\"}}",
        "m",
    )
    .await;
    assert!(!failure.provider_content_filter, "{failure:?}");
    assert!(!failure.failover_eligible, "{failure:?}");
}

#[tokio::test]
async fn an_aggregators_wrapped_typed_refusal_code_takes_its_rules() {
    let wrapped = |code: &str| {
        format!(
            r#"{{"error":{{"message":"Provider returned error","code":400,"metadata":{{"raw":"{{\"error\":{{\"code\":\"{code}\",\"message\":\"blocked\"}}}}","provider_name":"Relay"}}}}}}"#
        )
    };
    let filtered = open_against_body("400 Bad Request", &wrapped("content_filter"), "m").await;
    assert!(is_provider_refusal(&filtered), "{filtered:?}");
    // Azure's filter names `param: prompt`; the typed code still decides.
    let with_param = r#"{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":"{\"error\":{\"code\":\"content_filter\",\"param\":\"prompt\",\"message\":\"blocked\"}}","provider_name":"Relay"}}}"#;
    let azure = open_against_body("400 Bad Request", with_param, "m").await;
    assert!(is_provider_refusal(&azure), "{azure:?}");
    let generic = open_against_body("400 Bad Request", &wrapped("refusal"), "m").await;
    assert_eq!(generic.failure_class, FailureClass::Refusal);
    assert!(!generic.provider_content_filter);
}
