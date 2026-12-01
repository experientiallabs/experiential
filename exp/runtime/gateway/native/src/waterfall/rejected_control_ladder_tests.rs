//! Ladder tests for the refused-sampling-control redial, on the scripted
//! control plane and local rungs of `ladder_tests`: a pre-output 400 naming an
//! allow-listed field the dial carried re-dials the same rung once without it
//! through a new reservation, the caller is told, and later requests on the
//! lane leave the field out before the first dial. Every test dials its own
//! rung (a fresh port), so the process-wide lane memory never crosses tests.

use std::time::Duration;

use serde_json::{json, Value};

use super::ladder_tests::{block_on, finish, spawn_rung, wire, Answer, Harness, TEXT_FRAME};
use super::*;

/// OpenAI's answer to a sampling field a reasoning model does not take.
const TEMPERATURE_REFUSED: &str = concat!(
    "{\"error\":{\"message\":\"Unsupported parameter: 'temperature' is not supported with this model.\",",
    "\"type\":\"invalid_request_error\",\"param\":\"temperature\",\"code\":\"unsupported_parameter\"}}"
);

/// The same lane's answer for nucleus sampling.
const TOP_P_REFUSED: &str = concat!(
    "{\"error\":{\"message\":\"Unknown parameter: 'top_p'.\",",
    "\"type\":\"invalid_request_error\",\"param\":\"top_p\",\"code\":\"unknown_parameter\"}}"
);

/// A refusal naming a field that is not an optional sampling control.
const EFFORT_REFUSED: &str = concat!(
    "{\"error\":{\"message\":\"Unsupported parameter: 'reasoning_effort' is not supported with this model.\",",
    "\"type\":\"invalid_request_error\",\"param\":\"reasoning_effort\",\"code\":\"unsupported_parameter\"}}"
);

/// The same refusal arriving inside an opened stream.
const TEMPERATURE_REFUSED_FRAME: &str = concat!(
    "{\"error\":{\"message\":\"Unsupported parameter: 'temperature' is not supported with this model.\",",
    "\"type\":\"invalid_request_error\",\"code\":\"unsupported_parameter\"}}"
);

/// One chat rung whose dial carries temperature and top_p beside the request.
fn sampled_wire(url: &str) -> DeploymentWire {
    let mut wire = wire("sampled", url, 0);
    wire.upstream_payload["temperature"] = json!(0.2);
    wire.upstream_payload["top_p"] = json!(0.9);
    wire.upstream_payload["tools"] = json!([{"type": "function", "function": {"name": "f"}}]);
    wire
}

fn sent(rung: &super::ladder_tests::Rung, index: usize) -> Value {
    serde_json::from_str(&rung.bodies.lock().unwrap()[index]).unwrap()
}

#[test]
fn a_refused_temperature_is_dropped_redialed_once_disclosed_and_remembered() {
    block_on(async {
        let harness = Harness::new();
        let before = METRICS.snapshot();
        let rung = spawn_rung(vec![
            Answer::Rejected(TEMPERATURE_REFUSED),
            Answer::Stream(&[TEXT_FRAME]),
            Answer::Stream(&[TEXT_FRAME]),
        ])
        .await;
        let route = [sampled_wire(&rung.url)];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Committed(committed) = finish(guard, won).await else {
            panic!("the same rung serves the request without temperature");
        };
        assert_eq!(committed.depth, 0);
        assert_eq!(
            committed.dropped_controls,
            ["temperature->dropped(rejected_by_provider)"]
        );
        assert!(!committed.encrypted_reasoning_stripped);
        drop(committed);
        assert_eq!(sent(&rung, 0)["temperature"], 0.2);
        let retried = sent(&rung, 1);
        assert!(retried.get("temperature").is_none());
        assert_eq!(retried["top_p"], 0.9, "only the named field leaves");
        assert_eq!(retried["tools"][0]["function"]["name"], "f");
        assert_eq!(retried["messages"][0]["content"], "hi");

        // Two reservations on the same rung: the refused one settled failed
        // with no usage (unbilled), the redial a same-rung repair.
        let story = harness.story().await;
        let starts = story["starts"].as_array().unwrap();
        let settles = story["settles"].as_array().unwrap();
        assert_eq!(starts.len(), 2);
        assert_eq!(starts[1]["reasoning_repair"], true);
        assert_eq!(starts[1]["current_depth"], 0);
        assert_eq!(settles.len(), 2);
        assert_eq!(settles[0]["outcome"], "failed");
        assert!(settles[0].get("usage").is_none_or(Value::is_null));
        assert_eq!(settles[0]["failure"]["failure_class"], "invalid_request");
        assert_eq!(settles[0]["finalize"], false);
        let after = METRICS.snapshot();
        assert!(
            after["rejected_control_dropped"].as_u64()
                > before["rejected_control_dropped"].as_u64()
        );

        // The next request on the lane drops the field before its only dial.
        let harness = Harness::new();
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Committed(committed) = finish(guard, won).await else {
            panic!("the remembered drop serves on the first dial");
        };
        assert_eq!(
            committed.dropped_controls,
            ["temperature->dropped(rejected_by_provider)"]
        );
        drop(committed);
        assert_eq!(rung.bodies.lock().unwrap().len(), 3);
        assert!(sent(&rung, 2).get("temperature").is_none());
        let story = harness.story().await;
        assert_eq!(story["starts"].as_array().unwrap().len(), 1);
        assert!(
            METRICS.snapshot()["rejected_control_dropped_proactive"].as_u64()
                > before["rejected_control_dropped_proactive"].as_u64()
        );
    });
}

#[test]
fn a_second_refused_control_surfaces_its_400_and_is_still_learned() {
    block_on(async {
        let harness = Harness::new();
        let rung = spawn_rung(vec![
            Answer::Rejected(TEMPERATURE_REFUSED),
            Answer::Rejected(TOP_P_REFUSED),
            Answer::Stream(&[TEXT_FRAME]),
        ])
        .await;
        let route = [sampled_wire(&rung.url)];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Failed(error) = finish(guard, won).await else {
            panic!("one redial per request: the second refusal is the answer");
        };
        assert_eq!(error.status_code, 400);
        assert_eq!(rung.bodies.lock().unwrap().len(), 2);
        assert_eq!(harness.story().await["starts"].as_array().unwrap().len(), 2);

        // Both refusals were learned: the next request sends neither.
        let harness = Harness::new();
        let (won, guard) = harness.run(&route, None, Duration::from_secs(30)).await;
        let Won::Committed(committed) = finish(guard, won).await else {
            panic!("the lane serves once both fields are left out");
        };
        assert_eq!(
            committed.dropped_controls,
            [
                "temperature->dropped(rejected_by_provider)",
                "top_p->dropped(rejected_by_provider)",
            ]
        );
        drop(committed);
        let third = sent(&rung, 2);
        assert!(third.get("temperature").is_none() && third.get("top_p").is_none());
    });
}

#[test]
fn a_refusal_naming_a_field_off_the_allow_list_is_not_redialed() {
    block_on(async {
        let harness = Harness::new();
        let rung = spawn_rung(vec![Answer::Rejected(EFFORT_REFUSED)]).await;
        let mut wire = sampled_wire(&rung.url);
        wire.upstream_payload["reasoning_effort"] = json!("low");
        let (won, guard) = harness.run(&[wire], None, Duration::from_secs(30)).await;
        assert!(matches!(finish(guard, won).await, Won::Failed(_)));
        assert_eq!(rung.bodies.lock().unwrap().len(), 1);
        assert_eq!(harness.story().await["starts"].as_array().unwrap().len(), 1);
    });
}

#[test]
fn no_redial_once_the_stream_opened_or_output_started() {
    block_on(async {
        // Output reached the caller before the in-stream refusal: committed.
        let harness = Harness::new();
        let rung = spawn_rung(vec![Answer::Stream(&[
            TEXT_FRAME,
            TEMPERATURE_REFUSED_FRAME,
        ])])
        .await;
        let (won, guard) = harness
            .run(&[sampled_wire(&rung.url)], None, Duration::from_secs(30))
            .await;
        let Won::Committed(committed) = finish(guard, won).await else {
            panic!("the first text commits the rung");
        };
        assert!(committed.dropped_controls.is_empty());
        drop(committed);
        assert_eq!(rung.bodies.lock().unwrap().len(), 1);

        // The provider opened the stream, then refused before any output.
        let harness = Harness::new();
        let rung = spawn_rung(vec![Answer::Stream(&[TEMPERATURE_REFUSED_FRAME])]).await;
        let (won, guard) = harness
            .run(&[sampled_wire(&rung.url)], None, Duration::from_secs(30))
            .await;
        assert!(matches!(finish(guard, won).await, Won::Failed(_)));
        assert_eq!(rung.bodies.lock().unwrap().len(), 1);
    });
}
