//! A provider's own content filter refusing a request before anything reached
//! the caller fails over once, to a rung of another provider; the model's own
//! refusal, a second filter refusal, a rung of the same provider, and a live
//! stream that already sent the caller a delta keep their answer.

use std::time::{Duration, Instant};

use serde_json::json;

use super::ladder_tests::{block_on, finish, spawn_rung, wire, Answer, Harness, TEXT_FRAME};
use super::*;
use crate::relay::collect_committed;

/// Azure AI Foundry's answer when its content safety layer blocks a
/// DeepSeek-V4.1-Flash output (live 2026-11-17): HTTP 400 carrying a
/// `chat.completion` whose first choice finished `content_filter`.
pub(super) const AZURE_FILTERED_BODY: &str = concat!(
    "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\",\"model\":\"DeepSeek-V4.1-Flash\",",
    "\"choices\":[{\"index\":0,\"finish_reason\":\"content_filter\",",
    "\"message\":{\"role\":\"assistant\",\"content\":\"\"},",
    "\"content_filter_results\":{\"error\":{\"code\":\"content_filter\",",
    "\"message\":\"Response content blocked by label 'MultiSeverity_SexualScore'.\"}}}]}"
);

/// A stream's closing chunk when the provider's filter cut it.
pub(super) const FILTER_FINISH_FRAME: &str =
    "{\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}";

/// A rung of `provider`.
fn provider_wire(deployment_id: &str, url: &str, provider: &str) -> DeploymentWire {
    DeploymentWire {
        native_tool_translation: Default::default(),
        provider: provider.to_string(),
        upstream: provider.to_string(),
        ..wire(deployment_id, url, 0)
    }
}

#[test]
fn an_azure_content_filter_refusal_is_served_by_another_providers_rung() {
    block_on(async {
        let harness = Harness::new();
        let azure = spawn_rung(vec![Answer::Rejected(AZURE_FILTERED_BODY)]).await;
        let sibling = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("azure", &azure.url, "azure_openai"),
            provider_wire("novita", &sibling.url, "openai"),
        ];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let won = finish(guard, won).await;
        let Won::Committed(committed) = won else {
            panic!("the unfiltered sibling serves the refused request");
        };
        assert_eq!(committed.depth, 1);
        drop(committed);
        assert_eq!(azure.accepted.lock().expect("lock").len(), 1);
        assert_eq!(sibling.accepted.lock().expect("lock").len(), 1);
        let story = harness.story().await;
        let starts = story["starts"].as_array().expect("starts");
        assert_eq!(starts.len(), 2);
        let failure = &starts[1]["failure"];
        assert_eq!(failure["failure_class"], "refusal");
        assert_eq!(failure["refusal_reason"], "content_policy");
        assert_eq!(failure["provider_content_filter"], true);
        assert_eq!(failure["failover_eligible"], true);
        assert_eq!(failure["retryable_same_deployment"], false);
        // The refused dial keeps its own attempt row; the ladder stays open.
        let settles = story["settles"].as_array().expect("settles");
        assert_eq!(settles.len(), 2);
        assert_eq!(settles[0]["outcome"], "failed");
        assert_eq!(settles[0]["finalize"], false);
        assert_eq!(settles[0]["failure"]["failure_class"], "refusal");
        assert_eq!(settles[0]["failure"]["provider_content_filter"], true);
        assert_eq!(settles[1]["outcome"], "completed");
    });
}

#[test]
fn a_content_filter_refusal_never_moves_to_a_rung_of_the_same_provider() {
    block_on(async {
        let harness = Harness::new();
        let azure = spawn_rung(vec![Answer::Rejected(AZURE_FILTERED_BODY)]).await;
        let other_azure = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("azure-east", &azure.url, "azure_openai"),
            provider_wire("azure-west", &other_azure.url, "azure_openai"),
        ];
        let (won, _guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Failed(error) = won else {
            panic!("the same provider's filter would refuse again: the refusal is the answer");
        };
        assert_eq!(error.status_code, 400);
        assert_eq!(error.code, "refusal");
        assert!(other_azure.accepted.lock().expect("lock").is_empty());
        let story = harness.story().await;
        assert_eq!(story["starts"].as_array().expect("starts").len(), 1);
        let settles = story["settles"].as_array().expect("settles");
        assert_eq!(settles.len(), 1);
        assert_eq!(settles[0]["finalize"], true);
    });
}

#[test]
fn a_second_content_filter_refusal_is_the_requests_answer() {
    block_on(async {
        let harness = Harness::new();
        harness
            .configure(json!({"rules": [null, null, null]}))
            .await;
        let azure = spawn_rung(vec![Answer::Rejected(AZURE_FILTERED_BODY)]).await;
        let filtered = spawn_rung(vec![Answer::Rejected(AZURE_FILTERED_BODY)]).await;
        let third = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("azure", &azure.url, "azure_openai"),
            provider_wire("bedrock", &filtered.url, "bedrock"),
            provider_wire("novita", &third.url, "openai"),
        ];
        let (won, _guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Failed(error) = won else {
            panic!("the failover is spent after one content-filter refusal");
        };
        assert_eq!(error.code, "refusal");
        assert_eq!(filtered.accepted.lock().expect("lock").len(), 1);
        assert!(third.accepted.lock().expect("lock").is_empty());
        let story = harness.story().await;
        assert_eq!(story["starts"].as_array().expect("starts").len(), 2);
        let settles = story["settles"].as_array().expect("settles");
        assert_eq!(settles.len(), 2);
        assert_eq!(settles[1]["finalize"], true);
        assert_eq!(settles[1]["failure"]["refusal_reason"], "content_policy");
    });
}

#[test]
fn the_models_own_refusal_never_fails_over() {
    block_on(async {
        let harness = Harness::new();
        // A refusal delta is the model declining in its own words, even when
        // the provider closes the turn with a filter finish.
        let declined = spawn_rung(vec![Answer::Stream(&[
            "{\"choices\":[{\"delta\":{\"refusal\":\"I can't help with that.\"}}]}",
            FILTER_FINISH_FRAME,
        ])])
        .await;
        let sibling = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("azure", &declined.url, "azure_openai"),
            provider_wire("novita", &sibling.url, "openai"),
        ];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let won = finish(guard, won).await;
        if let Won::Committed(committed) = &won {
            assert_eq!(committed.depth, 0, "the model's refusal is the answer");
        }
        assert!(sibling.accepted.lock().expect("lock").is_empty());
        let story = harness.story().await;
        assert_eq!(story["starts"].as_array().expect("starts").len(), 1);
    });
}

#[test]
fn a_live_stream_cut_by_the_filter_after_a_delta_keeps_its_terminal_error() {
    block_on(async {
        let harness = Harness::new();
        let azure = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME, FILTER_FINISH_FRAME])]).await;
        let sibling = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("azure", &azure.url, "azure_openai"),
            provider_wire("novita", &sibling.url, "openai"),
        ];
        let (won, mut guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Committed(mut committed) = won else {
            panic!("the first delta commits the live stream");
        };
        assert_eq!(committed.depth, 0);
        // The surface drains the live relay and meets the refusal itself; it
        // ends the stream with the protocol's error event, as before.
        let events = collect_committed(
            &mut committed,
            Instant::now() + Duration::from_secs(10),
            Duration::from_secs(10),
            Instant::now(),
        )
        .await
        .expect("the stream reaches its terminal");
        let Some(Event::Failed(failure)) = events.last() else {
            panic!("the filter's refusal is the stream's terminal");
        };
        assert_eq!(failure.failure_class, FailureClass::Refusal);
        guard.settle("failed", None, &[], Some(failure), true).await;
        assert!(sibling.accepted.lock().expect("lock").is_empty());
        let story = harness.story().await;
        assert_eq!(story["starts"].as_array().expect("starts").len(), 1);
    });
}

#[test]
fn a_rung_that_opted_into_content_policy_takes_a_streamed_filter_finish() {
    block_on(async {
        let harness = Harness::new();
        harness
            .configure(json!({"rules": [null, ["refusal:content_policy"]]}))
            .await;
        let azure = spawn_rung(vec![Answer::Stream(&[FILTER_FINISH_FRAME])]).await;
        let opted = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        // Same provider, so the one-shot gate does not apply: the rung's own
        // opt-in is what takes the refusal, and the filter marker waits
        // uncommitted so it can.
        let route = [
            provider_wire("azure-east", &azure.url, "azure_openai"),
            DeploymentWire {
                native_tool_translation: Default::default(),
                failover_only_on: Some(vec!["refusal:content_policy".to_string()]),
                ..provider_wire("azure-west", &opted.url, "azure_openai")
            },
        ];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let won = finish(guard, won).await;
        let Won::Committed(committed) = won else {
            panic!("the opted-in rung serves the filtered request");
        };
        assert_eq!(committed.depth, 1);
        drop(committed);
        let story = harness.story().await;
        let starts = story["starts"].as_array().expect("starts");
        assert_eq!(starts[1]["failure"]["provider_content_filter"], true);
        // Not promoted: the rung's rule, not the gate, advanced it.
        assert_eq!(starts[1]["failure"]["failover_eligible"], false);
    });
}

#[test]
fn a_responses_stream_the_filter_cut_before_output_fails_over() {
    block_on(async {
        let harness = Harness::new();
        let azure = spawn_rung(vec![Answer::ResponsesFailed(concat!(
            "{\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",",
            "\"incomplete_details\":{\"reason\":\"content_filter\"},",
            "\"usage\":{\"input_tokens\":12,\"output_tokens\":0,\"total_tokens\":12}}}"
        ))])
        .await;
        let sibling = spawn_rung(vec![Answer::ResponsesStream(&[
            super::ladder_tests::RESPONSES_TEXT_FRAME,
        ])])
        .await;
        let mut first = super::ladder_tests::responses_wire("azure", &azure.url, &[]);
        first.provider = "azure_openai".to_string();
        first.upstream = "azure_openai".to_string();
        let second = super::ladder_tests::responses_wire("novita", &sibling.url, &[]);
        let route = [first, second];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let won = finish(guard, won).await;
        let Won::Committed(committed) = won else {
            panic!("another provider serves the filtered Responses turn");
        };
        assert_eq!(committed.depth, 1);
        drop(committed);
        let story = harness.story().await;
        assert_eq!(
            story["starts"][1]["failure"]["provider_content_filter"],
            true
        );
        assert_eq!(
            story["settles"][0]["failure"]["provider_content_filter"],
            true
        );
    });
}

#[test]
fn a_typed_content_filter_code_under_403_fails_over_as_a_filter() {
    block_on(async {
        let harness = Harness::new();
        let azure = spawn_rung(vec![Answer::Forbidden(concat!(
            "{\"error\":{\"code\":\"content_filter\",",
            "\"message\":\"The response was filtered due to the prompt triggering ",
            "the content management policy.\"}}"
        ))])
        .await;
        let sibling = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("azure", &azure.url, "azure_openai"),
            provider_wire("novita", &sibling.url, "openai"),
        ];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let won = finish(guard, won).await;
        let Won::Committed(committed) = won else {
            panic!("the 403 filter verdict fails over like any provider filter");
        };
        assert_eq!(committed.depth, 1);
        drop(committed);
        let story = harness.story().await;
        let failure = &story["starts"][1]["failure"];
        assert_eq!(failure["failure_class"], "refusal");
        assert_eq!(failure["provider_content_filter"], true);
    });
}

#[test]
fn a_rule_rungs_own_opt_in_does_not_spend_the_one_shot_gate() {
    block_on(async {
        let harness = Harness::new();
        harness
            .configure(json!({"rules": [null, ["refusal:content_policy"], null]}))
            .await;
        let azure = spawn_rung(vec![Answer::Rejected(AZURE_FILTERED_BODY)]).await;
        let opted = spawn_rung(vec![Answer::Rejected(AZURE_FILTERED_BODY)]).await;
        let sibling = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("azure-east", &azure.url, "azure_openai"),
            DeploymentWire {
                native_tool_translation: Default::default(),
                failover_only_on: Some(vec!["refusal:content_policy".to_string()]),
                ..provider_wire("azure-west", &opted.url, "azure_openai")
            },
            provider_wire("novita", &sibling.url, "openai"),
        ];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let won = finish(guard, won).await;
        let Won::Committed(committed) = won else {
            panic!("the other provider still takes the refusal after the rule rung's");
        };
        assert_eq!(committed.depth, 2);
        drop(committed);
        assert_eq!(opted.accepted.lock().expect("lock").len(), 1);
        assert_eq!(sibling.accepted.lock().expect("lock").len(), 1);
    });
}

/// OpenRouter's in-stream answer when Gemini blocks the OUTPUT under `reason`.
fn gemini_response_block(reason: &str) -> &'static str {
    Box::leak(
        format!(r#"{{"error":{{"code":502,"message":"Gemini blocked the response: {reason}"}}}}"#)
            .into_boxed_str(),
    )
}

#[test]
fn a_relayed_gemini_safety_block_is_served_by_another_providers_rung() {
    block_on(async {
        let harness = Harness::new();
        let frames: &'static [&'static str] =
            Box::leak(vec![gemini_response_block("SAFETY")].into_boxed_slice());
        let relay = spawn_rung(vec![Answer::Stream(frames)]).await;
        let sibling = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("openrouter", &relay.url, "openrouter"),
            provider_wire("google", &sibling.url, "gemini"),
        ];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Committed(committed) = finish(guard, won).await else {
            panic!("a content-policy block fails over once to another provider");
        };
        assert_eq!(committed.depth, 1);
        drop(committed);
        // Never redialed on the same lane.
        assert_eq!(relay.accepted.lock().expect("lock").len(), 1);
        let story = harness.story().await;
        let failure = &story["starts"][1]["failure"];
        assert_eq!(failure["failure_class"], "refusal");
        assert_eq!(failure["refusal_reason"], "content_policy");
        assert_eq!(failure["provider_content_filter"], true);
        assert_eq!(failure["retryable_same_deployment"], false);
    });
}

#[test]
fn a_relayed_gemini_other_block_is_the_requests_refusal_not_a_provider_failure() {
    block_on(async {
        let harness = Harness::new();
        let frames: &'static [&'static str] =
            Box::leak(vec![gemini_response_block("OTHER")].into_boxed_slice());
        let relay = spawn_rung(vec![Answer::Stream(frames)]).await;
        let sibling = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("openrouter", &relay.url, "openrouter"),
            provider_wire("google", &sibling.url, "gemini"),
        ];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Failed(error) = finish(guard, won).await else {
            panic!("an unspecified refusal is the request's answer, like any other");
        };
        assert_eq!(error.status_code, 400);
        assert_eq!(error.code, "refusal");
        assert_eq!(error.json_body()["error"]["refusal_reason"], "unspecified");
        assert!(!error.json_body().to_string().contains("OTHER"));
        assert_eq!(relay.accepted.lock().expect("lock").len(), 1);
        assert!(sibling.accepted.lock().expect("lock").is_empty());
        let story = harness.story().await;
        let settles = story["settles"].as_array().expect("settles");
        assert_eq!(settles.len(), 1);
        assert_eq!(settles[0]["finalize"], true);
        assert_eq!(settles[0]["failure"]["failure_class"], "refusal");
        assert_eq!(settles[0]["failure"]["refusal_reason"], "unspecified");
        assert_eq!(
            settles[0]["failure"]["provider_detail"],
            "502: Gemini blocked the response: OTHER"
        );
    });
}

/// OpenRelay's exact answer on DeepSeek-V4.1-Flash-1017 (live 2026-12-11):
/// HTTP 400, zero tokens, no content-policy code, only the sentence.
const OPENRELAY_REJECTED_BODY: &str = concat!(
    "{\"error\":{\"message\":\"the request was rejected by the model\",",
    "\"type\":\"invalid_request_error\"}}"
);

/// A genuinely malformed request: every rung would answer the same 400.
const MALFORMED_JSON_BODY: &str = concat!(
    "{\"error\":{\"message\":\"Failed to parse the request body as JSON: ",
    "expected value at line 1 column 1\",\"type\":\"invalid_request_error\"}}"
);

#[test]
fn openrelays_worded_refusal_is_served_by_another_providers_rung() {
    block_on(async {
        let harness = Harness::new();
        let openrelay = spawn_rung(vec![Answer::Rejected(OPENRELAY_REJECTED_BODY)]).await;
        let novita = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("openrelay", &openrelay.url, "openrelay"),
            provider_wire("novita", &novita.url, "novita"),
        ];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let won = finish(guard, won).await;
        let Won::Committed(committed) = won else {
            panic!("another provider serves the request OpenRelay refused");
        };
        assert_eq!(committed.depth, 1);
        drop(committed);
        assert_eq!(openrelay.accepted.lock().expect("lock").len(), 1);
        assert_eq!(novita.accepted.lock().expect("lock").len(), 1);
        let story = harness.story().await;
        let starts = story["starts"].as_array().expect("starts");
        assert_eq!(starts.len(), 2);
        let failure = &starts[1]["failure"];
        assert_eq!(failure["failure_class"], "refusal");
        assert_eq!(failure["refusal_reason"], "content_policy");
        assert_eq!(failure["provider_content_filter"], true);
        assert_eq!(failure["failover_eligible"], true);
        assert_eq!(failure["retryable_same_deployment"], false);
        assert_eq!(
            failure["provider_detail"],
            "the request was rejected by the model"
        );
        let settles = story["settles"].as_array().expect("settles");
        assert_eq!(settles.len(), 2);
        assert_eq!(settles[0]["outcome"], "failed");
        assert_eq!(settles[0]["finalize"], false);
        assert_eq!(settles[1]["outcome"], "completed");
    });
}

#[test]
fn a_malformed_request_is_one_400_and_never_fans_out() {
    block_on(async {
        let harness = Harness::new();
        let openrelay = spawn_rung(vec![Answer::Rejected(MALFORMED_JSON_BODY)]).await;
        let novita = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let azure = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("openrelay", &openrelay.url, "openrelay"),
            provider_wire("novita", &novita.url, "novita"),
            provider_wire("azure", &azure.url, "azure_openai"),
        ];
        let (won, _guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Failed(error) = won else {
            panic!("a malformed request is the caller's 400 on the first rung");
        };
        assert_eq!(error.status_code, 400);
        assert_ne!(error.code, "refusal");
        assert_eq!(openrelay.accepted.lock().expect("lock").len(), 1);
        assert!(novita.accepted.lock().expect("lock").is_empty());
        assert!(azure.accepted.lock().expect("lock").is_empty());
        let story = harness.story().await;
        assert_eq!(story["starts"].as_array().expect("starts").len(), 1);
        let settles = story["settles"].as_array().expect("settles");
        assert_eq!(settles.len(), 1);
        assert_eq!(settles[0]["finalize"], true);
        assert_eq!(settles[0]["failure"]["failure_class"], "invalid_request");
        assert_ne!(settles[0]["failure"]["provider_content_filter"], true);
    });
}

#[test]
fn a_worded_refusal_never_moves_to_a_rung_of_the_same_provider() {
    block_on(async {
        let harness = Harness::new();
        let first = spawn_rung(vec![Answer::Rejected(OPENRELAY_REJECTED_BODY)]).await;
        let second = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("openrelay-a", &first.url, "openrelay"),
            provider_wire("openrelay-b", &second.url, "openrelay"),
        ];
        let (won, _guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Failed(error) = won else {
            panic!("the same provider would refuse again: the refusal is the answer");
        };
        assert_eq!(error.status_code, 400);
        assert_eq!(error.code, "refusal");
        assert!(second.accepted.lock().expect("lock").is_empty());
    });
}

#[test]
fn a_worded_refusal_in_an_error_frame_before_output_fails_over() {
    block_on(async {
        let harness = Harness::new();
        let openrelay = spawn_rung(vec![Answer::Stream(&[
            "{\"error\":{\"message\":\"the request was rejected by the model\",\"type\":\"invalid_request_error\"}}",
        ])])
        .await;
        let novita = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            provider_wire("openrelay", &openrelay.url, "openrelay"),
            provider_wire("novita", &novita.url, "novita"),
        ];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let won = finish(guard, won).await;
        let Won::Committed(committed) = won else {
            panic!("another provider serves the request the error frame refused");
        };
        assert_eq!(committed.depth, 1);
        drop(committed);
        let story = harness.story().await;
        let failure = &story["starts"][1]["failure"];
        assert_eq!(failure["failure_class"], "refusal");
        assert_eq!(failure["provider_content_filter"], true);
    });
}

/// A rung on a generic OpenAI-compatible wire, attributed to `upstream`.
fn compatible_wire(deployment_id: &str, url: &str, upstream: &str) -> DeploymentWire {
    DeploymentWire {
        upstream: upstream.to_string(),
        ..provider_wire(deployment_id, url, "openai-compatible")
    }
}

#[test]
fn a_worded_refusal_moves_to_another_compatible_upstream() {
    block_on(async {
        let harness = Harness::new();
        let first = spawn_rung(vec![Answer::Rejected(OPENRELAY_REJECTED_BODY)]).await;
        let second = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        // Two OpenAI-compatible connections of two different companies: the
        // shared wire kind is not a shared content filter.
        let route = [
            compatible_wire("relay", &first.url, "openai-compatible/relay"),
            compatible_wire("other", &second.url, "openai-compatible/other"),
        ];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let won = finish(guard, won).await;
        let Won::Committed(committed) = won else {
            panic!("another compatible upstream serves the refused request");
        };
        assert_eq!(committed.depth, 1);
        drop(committed);
        assert_eq!(first.accepted.lock().expect("lock").len(), 1);
        assert_eq!(second.accepted.lock().expect("lock").len(), 1);
        let story = harness.story().await;
        let failure = &story["starts"][1]["failure"];
        assert_eq!(failure["provider_content_filter"], true);
        assert_eq!(failure["failover_eligible"], true);
    });
}

#[test]
fn a_worded_refusal_never_moves_to_the_same_compatible_upstream() {
    block_on(async {
        let harness = Harness::new();
        let first = spawn_rung(vec![Answer::Rejected(OPENRELAY_REJECTED_BODY)]).await;
        let second = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [
            compatible_wire("relay-a", &first.url, "openai-compatible/relay"),
            compatible_wire("relay-b", &second.url, "openai-compatible/relay"),
        ];
        let (won, _guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Failed(error) = won else {
            panic!("the same upstream would refuse again: the refusal is the answer");
        };
        assert_eq!(error.status_code, 400);
        assert_eq!(error.code, "refusal");
        assert!(second.accepted.lock().expect("lock").is_empty());
    });
}
