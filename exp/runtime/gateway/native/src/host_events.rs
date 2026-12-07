//! Content-free facts about served requests, handed to the host off the request path.
//!
//! A hosted gateway records facts about each request that only the HTTP
//! response shows: pre-admission refusals, failures, delivery timing, the
//! clamp the engine applied, an upstream's rate-limit headers. Today the host
//! re-derives them by parsing every response in its own front. This module
//! lets the engine emit them instead, as typed events on one bounded channel
//! the host drains in batches ([`drain_host_events`]).
//!
//! Two rules hold by construction:
//!
//! * **Content-free.** Every field of every event is a [`ContentFree`] type:
//!   a [`SafeLabel`] (a short identifier-shaped string, built from a static or
//!   validated against a narrow pattern), a [`BearerDigest`] (the sha256 of a
//!   key, never the key), a number, a bool, or an option of these. No prompt,
//!   completion or header value can ride an event; a new field of another
//!   type fails to compile in `host_events_test.rs`.
//! * **Never on the request path.** [`emit`] never blocks: with no consumer
//!   attached it does nothing (the engine behaves byte-identically), and a full
//!   channel drops the event and counts it per kind ([`host_event_drops`]).

// The producers (the emission sites on the response paths) land in the
// following commits of this draft PR; this allowance comes out with them,
// before the PR leaves draft.
#![cfg_attr(not(test), allow(dead_code))]

use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, LazyLock, Mutex};

/// The longest label an event may carry.
const MAXIMUM_LABEL_BYTES: usize = 128;
/// The most events one drain returns.
const MAXIMUM_DRAIN: usize = 10_000;

/// Marks the only types an event field may have.
pub(crate) trait ContentFree {}

impl ContentFree for bool {}
impl ContentFree for u16 {}
impl ContentFree for u32 {}
impl ContentFree for u64 {}
impl<T: ContentFree> ContentFree for Option<T> {}

/// A short identifier-shaped label: a route, an error code, a parameter path,
/// a deployment id. Never free text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub(crate) struct SafeLabel(String);

impl ContentFree for SafeLabel {}

impl SafeLabel {
    /// A label the engine names itself.
    pub(crate) fn of(label: &'static str) -> Self {
        Self(label.to_owned())
    }

    /// A label read from a request or a response, kept only when it is
    /// identifier-shaped: ASCII letters, digits and `_ . : / - [ ]`, at most
    /// [`MAXIMUM_LABEL_BYTES`]. Anything else (spaces, quotes, prose) is
    /// refused, so free text can never be laundered through a label.
    pub(crate) fn checked(value: &str) -> Option<Self> {
        let shaped = !value.is_empty()
            && value.len() <= MAXIMUM_LABEL_BYTES
            && value.bytes().all(|byte| {
                byte.is_ascii_alphanumeric()
                    || matches!(byte, b'_' | b'.' | b':' | b'/' | b'-' | b'[' | b']')
            });
        shaped.then(|| Self(value.to_owned()))
    }
}

/// The sha256 of a caller's key: attributes an event to an organization
/// without ever carrying the key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub(crate) struct BearerDigest(String);

impl ContentFree for BearerDigest {}

impl BearerDigest {
    /// Digest one raw bearer token.
    pub(crate) fn of(bearer: &str) -> Self {
        let digest = Sha256::digest(bearer.as_bytes());
        Self(digest.iter().map(|byte| format!("{byte:02x}")).collect())
    }
}

/// One content-free fact about a served request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum HostEvent {
    /// The engine refused a request before admitting it.
    Rejection {
        route: SafeLabel,
        status: u16,
        code: Option<SafeLabel>,
        param: Option<SafeLabel>,
        bearer: Option<BearerDigest>,
    },
    /// A served request ended in a failure status.
    Failure {
        route: SafeLabel,
        status: u16,
        failure_class: Option<SafeLabel>,
        deployment: Option<SafeLabel>,
    },
    /// How a response reached the caller.
    Delivery {
        route: SafeLabel,
        status: u16,
        first_byte_ms: Option<u64>,
        last_byte_ms: Option<u64>,
        terminal_frame: bool,
        client_disconnected: bool,
    },
    /// The engine clamped a request's output bound on a lane.
    Clamp {
        deployment: SafeLabel,
        requested: Option<u64>,
        applied: u64,
    },
    /// An upstream's rate-limit headers on a lane (numbers only).
    PlanWindow {
        deployment: SafeLabel,
        limit_requests: Option<u64>,
        remaining_requests: Option<u64>,
        limit_tokens: Option<u64>,
        remaining_tokens: Option<u64>,
    },
    /// A lane refused work because it was saturated.
    Saturation { deployment: Option<SafeLabel> },
}

/// The event kinds, in the order their drop counters are reported.
const KINDS: [&str; 6] = [
    "rejection",
    "failure",
    "delivery",
    "clamp",
    "plan_window",
    "saturation",
];

impl HostEvent {
    fn kind_index(&self) -> usize {
        match self {
            Self::Rejection { .. } => 0,
            Self::Failure { .. } => 1,
            Self::Delivery { .. } => 2,
            Self::Clamp { .. } => 3,
            Self::PlanWindow { .. } => 4,
            Self::Saturation { .. } => 5,
        }
    }
}

struct Channel {
    sender: mpsc::SyncSender<HostEvent>,
    receiver: Mutex<mpsc::Receiver<HostEvent>>,
}

static CHANNEL: LazyLock<Mutex<Option<Channel>>> = LazyLock::new(|| Mutex::new(None));
static DROPPED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Hand one event to the host; never blocks, never fails a request.
///
/// With no consumer attached this does nothing. A full channel drops the
/// event and counts it under its kind.
pub(crate) fn emit(event: HostEvent) {
    let Ok(guard) = CHANNEL.lock() else {
        return;
    };
    let Some(channel) = guard.as_ref() else {
        return;
    };
    let kind = event.kind_index();
    if channel.sender.try_send(event).is_err() {
        DROPPED[kind].fetch_add(1, Ordering::Relaxed);
    }
}

/// Attach the host's consumer: from now on events are queued, up to `capacity`.
///
/// Attaching again replaces the channel (events still queued are dropped and
/// counted).
pub(crate) fn attach(capacity: usize) {
    let (sender, receiver) = mpsc::sync_channel(capacity.max(1));
    if let Ok(mut guard) = CHANNEL.lock() {
        if let Some(previous) = guard.take() {
            if let Ok(queued) = previous.receiver.lock() {
                for event in queued.try_iter() {
                    DROPPED[event.kind_index()].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        *guard = Some(Channel {
            sender,
            receiver: Mutex::new(receiver),
        });
    }
}

/// Up to `maximum` queued events, oldest first.
pub(crate) fn drain(maximum: usize) -> Vec<HostEvent> {
    let Ok(guard) = CHANNEL.lock() else {
        return Vec::new();
    };
    let Some(channel) = guard.as_ref() else {
        return Vec::new();
    };
    let Ok(receiver) = channel.receiver.lock() else {
        return Vec::new();
    };
    receiver
        .try_iter()
        .take(maximum.min(MAXIMUM_DRAIN))
        .collect()
}

/// Attach the host's event consumer with a bounded queue of `capacity` events.
#[pyfunction]
pub(crate) fn attach_host_events(capacity: usize) {
    attach(capacity);
}

/// Drain up to `maximum` queued events, each as one JSON object string.
#[pyfunction]
#[pyo3(signature = (maximum=1000))]
pub(crate) fn drain_host_events(py: Python<'_>, maximum: usize) -> Vec<String> {
    py.detach(|| drain(maximum))
        .into_iter()
        .filter_map(|event| serde_json::to_string(&event).ok())
        .collect()
}

/// Events dropped since start, by kind (a full queue or a replaced consumer).
#[pyfunction]
pub(crate) fn host_event_drops(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let drops = PyDict::new(py);
    for (kind, counter) in KINDS.iter().zip(DROPPED.iter()) {
        drops.set_item(*kind, counter.load(Ordering::Relaxed))?;
    }
    Ok(drops)
}

#[cfg(test)]
#[path = "host_events_test.rs"]
mod tests;
