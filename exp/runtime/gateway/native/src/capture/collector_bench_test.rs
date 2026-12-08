//! Collector micro-benchmarks (ignored by default): the admission-side calls
//! with many captures held, single-threaded and contended.
//!
//! Run: `cargo test --release --no-default-features capture_pending -- --ignored --nocapture`.

use super::tests::{collector, config, request, response};
use super::*;
use serde_json::json;

/// Micro-benchmark (ignored by default): the admission-side collector calls with
/// `pending` entries already held, as under load or with retained captures.
/// Run: `cargo test --release capture_pending_bench -- --ignored --nocapture`.
#[test]
#[ignore = "micro-benchmark"]
fn capture_pending_bench() {
    // The configuration caps pending records at 4096 (`Configuration::validate`).
    for pending in [10usize, 1_000, 2_000] {
        let mut configuration = config();
        configuration.maximum_pending_records = pending + 2_000;
        configuration.maximum_pending_bytes = 256 * 1024 * 1024;
        configuration.ttl_seconds = 3_600;
        let (collector, _receiver) = collector(configuration);
        for n in 0..pending {
            assert!(collector.begin(request(&format!("held-{n}"))));
        }
        let rounds = 2_000u32;
        let envelope = |id: &str| {
            serde_json::to_vec(&json!({
                "request_id": id,
                "scope": {"organization_id": "org", "identity_id": "identity", "application_id": "alias"},
                "protocol": "chat_completions",
                "model_id": null,
                "context": {"schema_version": 1, "request": {"messages": [{"role": "user", "content": "task ".repeat(200)}]}},
            }))
            .unwrap()
        };
        let bodies: Vec<(String, Vec<u8>)> = (0..rounds)
            .map(|n| {
                let id = format!("bench-{n}");
                let body = envelope(&id);
                (id, body)
            })
            .collect();
        let started = Instant::now();
        for (_, body) in &bodies {
            assert!(crate::capture::python::begin_bytes(&collector, body));
        }
        let begin = started.elapsed() / rounds;
        let started = Instant::now();
        for (id, _) in &bodies {
            collector.select_model(id, "model");
        }
        let select = started.elapsed() / rounds;
        let started = Instant::now();
        for (id, _) in &bodies {
            collector.settle(id, false, false);
        }
        let settle = started.elapsed() / rounds;
        println!(
            "pending={pending:>6} begin_bytes={begin:>10.2?} select_model={select:>10.2?} settle={settle:>10.2?}"
        );
    }
}

/// Contended variant: `threads` workers each run begin, select, settle and
/// finish cycles at once over `pending` held entries (the shape of a burst).
#[test]
#[ignore = "micro-benchmark"]
fn capture_pending_contended_bench() {
    for (pending, threads) in [(10usize, 1usize), (10, 8), (2_000, 8), (2_000, 32)] {
        let mut configuration = config();
        configuration.maximum_pending_records = 4_096;
        configuration.maximum_pending_bytes = 256 * 1024 * 1024;
        configuration.maximum_response_bytes = 64 * 1024;
        configuration.ttl_seconds = 3_600;
        configuration.delivery = Limits {
            maximum_records: 2_000,
            maximum_bytes: 64 * 1024 * 1024,
            maximum_record_bytes: 1024 * 1024,
        };
        let (collector, receiver) = collector(configuration);
        std::thread::spawn(move || for _ in receiver {});
        for n in 0..pending {
            assert!(collector.begin(request(&format!("held-{n}"))));
        }
        let rounds = 500usize;
        let started = Instant::now();
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let collector = collector.clone();
                std::thread::spawn(move || {
                    let mut worst = Duration::ZERO;
                    let mut total = Duration::ZERO;
                    for n in 0..rounds {
                        let id = format!("bench-{t}-{n}");
                        let body = serde_json::to_vec(&json!({
                            "request_id": id,
                            "scope": {"organization_id": "org", "identity_id": "identity", "application_id": "alias"},
                            "protocol": "chat_completions",
                            "model_id": null,
                            "context": {"schema_version": 1, "request": {"messages": [{"role": "user", "content": "task ".repeat(200)}]}},
                        }))
                        .unwrap();
                        let begin = Instant::now();
                        let admitted = crate::capture::python::begin_bytes(&collector, &body);
                        let took = begin.elapsed();
                        total += took;
                        worst = worst.max(took);
                        if admitted {
                            collector.select_model(&id, "model");
                            collector.settle(&id, true, true);
                            collector.finish(&id, Some(response()), Some("p".into()));
                        }
                    }
                    (total, worst)
                })
            })
            .collect();
        let mut total = Duration::ZERO;
        let mut worst = Duration::ZERO;
        for handle in handles {
            let (t, w) = handle.join().unwrap();
            total += t;
            worst = worst.max(w);
        }
        let calls = u32::try_from(rounds * threads).unwrap();
        println!(
            "pending={pending:>5} threads={threads:>2} begin_bytes mean={:>9.2?} worst={worst:>9.2?} wall={:>8.2?}",
            total / calls,
            started.elapsed()
        );
    }
}
