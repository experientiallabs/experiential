//! An output-less `stop` takes the ladder: a rung that reports zero output
//! tokens and delivered nothing redials, then the next rung answers.

use std::time::Duration;

use super::ladder_tests::{block_on, finish, spawn_rung, wire, Answer, Harness, TEXT_FRAME};
use super::*;

/// A usage chunk reporting zero output tokens.
const ZERO_USAGE_FRAME: &str =
    "{\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":0}}";
/// A plain `stop` finish chunk with no content.
const STOP_FRAME: &str = "{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}";

#[test]
fn a_stop_reporting_zero_tokens_with_no_output_redials_then_fails_over() {
    block_on(async {
        let harness = Harness::new();
        // The rung answers `stop` with a usage report of zero output tokens
        // and nothing else, on the first dial and on its redial: an empty
        // completion, so the next rung answers before anything committed.
        let rung_a = spawn_rung(vec![
            Answer::Stream(&[ZERO_USAGE_FRAME, STOP_FRAME]),
            Answer::Stream(&[ZERO_USAGE_FRAME, STOP_FRAME]),
        ])
        .await;
        let rung_b = spawn_rung(vec![Answer::Stream(&[TEXT_FRAME])]).await;
        let route = [wire("a", &rung_a.url, 0), wire("b", &rung_b.url, 0)];
        let (won, guard) = harness.run(&route, None, Duration::from_secs(60)).await;
        let won = finish(guard, won).await;
        let Won::Committed(committed) = won else {
            panic!("the next rung answers the empty stop");
        };
        assert_eq!(committed.depth, 1);
        drop(committed);
        let story = harness.story().await;
        let settles = story["settles"].as_array().expect("settles");
        let empty = settles
            .iter()
            .filter(|settle| settle["failure"]["failure_class"] == "empty_completion")
            .count();
        assert!(empty >= 1, "{settles:?}");
        assert!(!rung_b.accepted.lock().expect("lock").is_empty());
    });
}
