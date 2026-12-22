//! The first reservation carries the request's admission queueing: the
//! post-admission permit wait and the handoff from admit's reply, never on a redial.

use std::sync::{atomic::AtomicUsize, Arc};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::ladder_tests::{
    block_on, finish, spawn_rung, wire, Answer, Harness, SCHEDULE, TEXT_FRAME,
};
use super::*;

/// Drive one ladder whose guard waited `permit_wait` for its permit after admission.
async fn run_after_permit_wait(
    harness: &Harness,
    route: &[DeploymentWire],
    permit_wait: Option<Duration>,
) -> (Won, AttemptGuard) {
    let mut guard = AttemptGuard::new(
        harness.bridge.clone(),
        Arc::new(AtomicUsize::new(0)),
        "request-throttle".to_string(),
        Instant::now(),
    );
    guard.permit_wait_ms = permit_wait.map(|waited| waited.as_millis() as u64);
    let context = WaterfallContext {
        pre_first_byte_deadline: None,
        bridge: &harness.bridge,
        http: &harness.http,
        request_id: "request-throttle",
        raw_key: "key",
        caller_scope: Some("org:key-holder"),
        route,
        policy: RoutePolicy {
            maximum_total_attempts: 8,
            maximum_same_deployment_attempts: 2,
            refusal_failover: false,
            throttle_redial: Some(SCHEDULE),
            physical_route_cap: None,
            backoff: None,
        },
        deadline: Instant::now() + Duration::from_secs(60),
        time_to_first_byte: Duration::from_secs(5),
        time_to_first_byte_slope_seconds_per_million_input_tokens: 0.0,
        time_to_first_token: Duration::from_secs(120),
        approximate_input_tokens: 10.0,
        chat_logprobs: false,
        capture_logprobs: false,
        output_less_retention: None,
        output_token_cap: None,
        tool_search: None,
        output_guardrails: None,
        buffered: &[],
    };
    let won = acquire_attempt(&context, &mut guard).await;
    (won, guard)
}

#[test]
fn only_the_first_reservation_reports_the_admission_queueing() {
    block_on(async {
        let harness = Harness::new();
        let rung_a = spawn_rung(vec![Answer::Throttle(None), Answer::Stream(&[TEXT_FRAME])]).await;
        let rung_b = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [wire("a", &rung_a.url, 2), wire("b", &rung_b.url, 0)];
        let (won, guard) =
            run_after_permit_wait(&harness, &route, Some(Duration::from_millis(12))).await;
        assert!(matches!(finish(guard, won).await, Won::Committed(_)));
        let story = harness.story().await;
        let starts = story["starts"].as_array().expect("starts");
        assert!(
            starts.len() >= 2,
            "the throttle forces a second reservation"
        );
        assert_eq!(starts[0]["permit_wait_ms"], 12);
        assert!(starts[0]["handoff_ms"].as_u64().is_some());
        for start in &starts[1..] {
            assert_eq!(start["permit_wait_ms"], Value::Null);
            assert_eq!(start["handoff_ms"], Value::Null);
        }
    });
}

#[test]
fn a_route_that_took_no_permit_reports_no_permit_wait() {
    block_on(async {
        let harness = Harness::new();
        let rung_a = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [wire("a", &rung_a.url, 0)];
        let (won, guard) = run_after_permit_wait(&harness, &route, None).await;
        assert!(matches!(finish(guard, won).await, Won::Committed(_)));
        let story = harness.story().await;
        assert_eq!(story["starts"][0]["permit_wait_ms"], Value::Null);
        assert!(story["starts"][0]["handoff_ms"].as_u64().is_some());
    });
}
