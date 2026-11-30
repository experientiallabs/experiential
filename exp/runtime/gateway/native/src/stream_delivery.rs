//! Subscriber liveness and SSE keepalives, independent of provider read clocks.

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use tokio::sync::mpsc;

use crate::errors::Failure;
use crate::events::Event;
use crate::guardrails::input_latch::InputLatch;
use crate::output_pacing::{event_output_tokens, OutputPacer};
use crate::respond::send_bounded;

const HEARTBEAT_PERIOD: Duration = Duration::from_secs(1);
const HEARTBEAT: &[u8] = b": keepalive\n\n";

/// A keyed owner keeps producing its bounded replay when its subscriber leaves.
/// An unkeyed stream stops work as soon as its body receiver is dropped.
pub(crate) struct Delivery {
    sender: mpsc::Sender<Result<Bytes, std::io::Error>>,
    keyed: bool,
    last_public: Instant,
    pacer: Option<OutputPacer>,
    input: Option<Arc<InputLatch>>,
}

impl Delivery {
    pub(crate) fn new(sender: mpsc::Sender<Result<Bytes, std::io::Error>>, keyed: bool) -> Self {
        Self {
            sender,
            keyed,
            last_public: Instant::now(),
            pacer: None,
            input: None,
        }
    }

    /// Attach the admitted input check without starting another classifier call.
    pub(crate) fn guarded(mut self, input: Option<Arc<InputLatch>>) -> Self {
        self.input = input;
        self
    }

    /// Finalize input enforcement when output completes; later verdicts cannot rewrite it.
    pub(crate) fn finish_input(&self) -> Result<(), Failure> {
        self.input.as_ref().map_or(Ok(()), |input| {
            input.finish_inspection().map_err(|failure| failure.failure)
        })
    }

    /// Freeze one terminal failure so output and settlement agree if a block races it.
    pub(crate) fn terminal_failure(&self, fallback: Failure) -> (Failure, bool) {
        match self.finish_input() {
            Err(failure) => (failure.boundary(), true),
            Ok(()) => (fallback.boundary(), false),
        }
    }

    /// Pace released output at the committed attempt's rate, if any (set
    /// only on a self-hosted rung under the host's class throttle).
    pub(crate) fn paced(mut self, tokens_per_second: Option<f64>) -> Self {
        self.pacer = OutputPacer::new(tokens_per_second);
        self
    }

    /// Hold one batch of released events until the pace allows it, then hand
    /// it back. Unpaced streams return at once without awaiting. The wait
    /// keeps SSE heartbeats flowing, never outlives `deadline`, and ends
    /// early when an unkeyed subscriber leaves (the next send reports it).
    pub(crate) async fn pace(
        &mut self,
        events: Vec<Event>,
        deadline: Instant,
    ) -> Result<Vec<Event>, Failure> {
        let Some(pacer) = self.pacer.as_mut() else {
            return Ok(events);
        };
        let tokens = events.iter().map(event_output_tokens).sum();
        let wait = pacer.delay(tokens, Instant::now());
        if !wait.is_zero() {
            let until = (Instant::now() + wait).min(deadline);
            let _ = self.next(tokio::time::sleep_until(until.into())).await?;
        }
        Ok(events)
    }

    /// Wait on ONE provider future. Keepalives never recreate that future,
    /// reset its chunk timeout, become output tokens, or enter replay capture.
    pub(crate) async fn next<F: Future>(
        &mut self,
        future: F,
    ) -> Result<Option<F::Output>, Failure> {
        tokio::pin!(future);
        loop {
            // Also checked between immediately ready hidden events: a busy
            // reasoning stream must not starve subscriber liveness or pings.
            if self.sender.is_closed() && !self.keyed {
                return Ok(None);
            }
            if self.last_public.elapsed() >= HEARTBEAT_PERIOD {
                self.heartbeat();
            }
            tokio::select! {
                biased;
                failure = blocked(&self.input) => return Err(failure),
                _ = self.sender.closed(), if !self.keyed => return Ok(None),
                result = &mut future => return Ok(Some(result)),
                _ = tokio::time::sleep_until((self.last_public + HEARTBEAT_PERIOD).into()) => {
                    self.heartbeat();
                }
            }
        }
    }

    /// An overflowed capture cannot outlive its subscriber, even with a key.
    /// The caller retains the replay lease until the attempt has settled.
    pub(crate) fn retain_replay(&mut self, replayable: bool) {
        self.keyed &= replayable;
    }

    fn heartbeat(&mut self) {
        // Heartbeats never block the provider reader behind a full channel.
        // Public frame sends remain bounded by the original request deadline.
        let _ = self.sender.try_send(Ok(Bytes::from_static(HEARTBEAT)));
        self.last_public = Instant::now();
    }

    pub(crate) async fn send(&mut self, deadline: Instant, data: Bytes) -> Result<bool, Failure> {
        if let Some(failure) = self.input.as_ref().and_then(|input| input.failure()) {
            return Err(failure.failure);
        }
        if self.keyed && self.sender.is_closed() {
            return Ok(true);
        }
        let delivered = tokio::select! {
            biased;
            failure = blocked(&self.input) => return Err(failure),
            delivered = send_bounded(&self.sender, deadline, data) => delivered,
        };
        if delivered {
            self.last_public = Instant::now();
        }
        Ok(delivered || (self.keyed && self.sender.is_closed()))
    }
}

async fn blocked(input: &Option<Arc<InputLatch>>) -> Failure {
    match input {
        Some(input) => input.blocked().await.failure,
        None => std::future::pending().await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guardrails::input_latch::PyOptionalInputDecision;
    use pyo3::prelude::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    struct Dropped(Arc<AtomicUsize>);
    impl Drop for Dropped {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn quiet_disconnect_drops_one_pending_read_promptly() {
        let (sender, receiver) = mpsc::channel(1);
        let mut delivery = Delivery::new(sender, false);
        let drops = Arc::new(AtomicUsize::new(0));
        let held = Dropped(drops.clone());
        let read = async move {
            let _held = held;
            std::future::pending::<()>().await
        };
        drop(receiver);
        assert!(delivery.next(read).await.unwrap().is_none());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn heartbeat_does_not_restart_read_or_extend_its_timeout() {
        let (sender, mut receiver) = mpsc::channel(4);
        let mut delivery = Delivery::new(sender, false);
        let drops = Arc::new(AtomicUsize::new(0));
        let held = Dropped(drops.clone());
        let started = Instant::now();
        let read = async move {
            let _held = held;
            tokio::time::timeout(Duration::from_millis(1250), std::future::pending::<()>()).await
        };
        assert!(delivery.next(read).await.unwrap().unwrap().is_err());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(receiver.try_recv().unwrap().unwrap(), HEARTBEAT);
    }

    #[tokio::test]
    async fn replay_overflow_stops_detached_work_but_not_connected_delivery() {
        let (sender, mut receiver) = mpsc::channel(2);
        let mut delivery = Delivery::new(sender, true);
        let mut capture = Vec::new();
        assert!(super::super::capture_frame_bounded(
            &mut capture,
            b"abcd",
            true,
            4
        ));
        let replayable = super::super::capture_frame_bounded(&mut capture, b"e", true, 4);
        assert!(!replayable);
        delivery.retain_replay(replayable);
        assert!(delivery
            .send(
                Instant::now() + Duration::from_secs(1),
                Bytes::from_static(b"connected")
            )
            .await
            .unwrap());
        assert_eq!(receiver.recv().await.unwrap().unwrap(), b"connected"[..]);
        drop(receiver);
        assert!(tokio::time::timeout(
            Duration::from_millis(50),
            delivery.next(std::future::pending::<()>())
        )
        .await
        .expect("overflowed owner stops on loss")
        .unwrap()
        .is_none());
        assert_eq!(capture.capacity(), 0);
    }

    #[tokio::test]
    async fn unpaced_delivery_returns_events_without_waiting() {
        let (sender, _receiver) = mpsc::channel(4);
        let mut delivery = Delivery::new(sender, false);
        let events = vec![Event::TextDelta("x".repeat(40_000))];
        let started = Instant::now();
        let released = tokio::time::timeout(
            Duration::from_millis(50),
            delivery.pace(events, Instant::now() + Duration::from_secs(60)),
        )
        .await
        .expect("an unpaced stream never waits")
        .unwrap();
        assert_eq!(released.len(), 1);
        assert!(started.elapsed() < Duration::from_millis(50));
    }

    #[tokio::test]
    async fn paced_delivery_holds_output_to_the_rate_and_the_deadline() {
        let (sender, _receiver) = mpsc::channel(8);
        let mut delivery = Delivery::new(sender, false);
        delivery.pacer = OutputPacer::new(Some(100.0));
        let far = Instant::now() + Duration::from_secs(60);
        let started = Instant::now();
        // 400 bytes = 100 tokens: the full one-second burst, released at once.
        delivery
            .pace(vec![Event::TextDelta("a".repeat(400))], far)
            .await
            .unwrap();
        assert!(started.elapsed() < Duration::from_millis(50));
        // 20 more tokens owe 200 ms at 100 tokens/second.
        let before = Instant::now();
        delivery
            .pace(vec![Event::TextDelta("a".repeat(80))], far)
            .await
            .unwrap();
        let waited = before.elapsed();
        assert!(waited >= Duration::from_millis(190), "{waited:?}");
        assert!(waited < Duration::from_millis(600), "{waited:?}");
        // A 10-second debt ends at a 150 ms deadline instead.
        let before = Instant::now();
        let near = before + Duration::from_millis(150);
        delivery
            .pace(vec![Event::TextDelta("a".repeat(4_000))], near)
            .await
            .unwrap();
        assert!(before.elapsed() < Duration::from_millis(600));
    }

    fn streaming_input() -> (Py<PyAny>, Arc<InputLatch>) {
        Python::initialize();
        Python::attach(|py| {
            let decision = py
                .get_type::<PyOptionalInputDecision>()
                .call1(("owned-stream", 0))
                .unwrap();
            decision
                .call_method1("continue_during_stream", (5000,))
                .unwrap();
            let input = decision
                .extract::<PyRef<'_, PyOptionalInputDecision>>()
                .unwrap()
                .inner
                .clone();
            (decision.unbind(), input)
        })
    }

    #[tokio::test]
    async fn block_interrupts_subscriber_backpressure_without_sending_the_held_frame() {
        let (decision, input) = streaming_input();
        let (sender, mut receiver) = mpsc::channel(1);
        sender
            .send(Ok(Bytes::from_static(b"already queued")))
            .await
            .unwrap();
        let mut delivery = Delivery::new(sender, false).guarded(Some(input));
        let publishing = async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            Python::attach(|py| {
                decision.call_method1(py, "publish", (r#"{"action":"error","failure":{"failure_class":"guardrail","safe_message":"Blocked."}}"#,)).unwrap();
            });
        };
        let sending = delivery.send(
            Instant::now() + Duration::from_secs(2),
            Bytes::from_static(b"held"),
        );
        let (sent, ()) = tokio::join!(sending, publishing);
        assert_eq!(
            sent.unwrap_err().failure_class,
            crate::errors::FailureClass::Guardrail
        );
        assert_eq!(receiver.try_recv().unwrap().unwrap(), b"already queued"[..]);
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn terminal_failure_freezes_the_same_input_decision_for_output_and_settlement() {
        use crate::errors::FailureClass;

        for denied in [false, true] {
            let (decision, input) = streaming_input();
            let publish = || {
                Python::attach(|py| {
                    decision.call_method1(py, "publish", (r#"{"action":"error","failure":{"failure_class":"guardrail","safe_message":"Input blocked."}}"#,)).unwrap().extract::<bool>(py).unwrap()
                })
            };
            if denied {
                assert!(publish());
            }
            let (sender, _receiver) = mpsc::channel(1);
            let delivery = Delivery::new(sender, false).guarded(Some(input.clone()));
            let (failure, input_denied) = delivery
                .terminal_failure(Failure::new(FailureClass::Timeout, "Provider timed out."));
            assert_eq!(input_denied, denied);
            assert_eq!(
                failure.failure_class,
                if denied {
                    FailureClass::Guardrail
                } else {
                    FailureClass::Timeout
                }
            );
            assert!(!publish());
            assert_eq!(input.failure().is_some(), denied);
        }
    }

    #[tokio::test]
    async fn keyed_owner_survives_subscriber_loss() {
        let (sender, receiver) = mpsc::channel(1);
        let mut delivery = Delivery::new(sender, true);
        drop(receiver);
        assert_eq!(delivery.next(async { 42 }).await.unwrap(), Some(42));
        assert!(delivery
            .send(Instant::now(), Bytes::from_static(b"answer"))
            .await
            .unwrap());
    }
}
