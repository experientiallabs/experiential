use super::*;

/// Pins the privacy invariant at compile time: every field of every variant
/// must be `ContentFree`. A new field must be listed here (the patterns
/// carry no `..`), and a field of any other type, a `String` from a request
/// body for example, fails `assert_content_free` and the crate's tests stop
/// compiling.
fn assert_content_free<T: ContentFree>(_: &T) {}

#[allow(clippy::too_many_lines)]
fn every_field_is_content_free(event: &HostEvent) {
    match event {
        HostEvent::Rejection {
            route,
            status,
            code,
            param,
            bearer,
        } => {
            assert_content_free(route);
            assert_content_free(status);
            assert_content_free(code);
            assert_content_free(param);
            assert_content_free(bearer);
        }
        HostEvent::Failure {
            route,
            status,
            failure_class,
            deployment,
        } => {
            assert_content_free(route);
            assert_content_free(status);
            assert_content_free(failure_class);
            assert_content_free(deployment);
        }
        HostEvent::Delivery {
            route,
            status,
            first_byte_ms,
            last_byte_ms,
            terminal_frame,
            client_disconnected,
        } => {
            assert_content_free(route);
            assert_content_free(status);
            assert_content_free(first_byte_ms);
            assert_content_free(last_byte_ms);
            assert_content_free(terminal_frame);
            assert_content_free(client_disconnected);
        }
        HostEvent::Clamp {
            deployment,
            requested,
            applied,
        } => {
            assert_content_free(deployment);
            assert_content_free(requested);
            assert_content_free(applied);
        }
        HostEvent::PlanWindow {
            deployment,
            limit_requests,
            remaining_requests,
            limit_tokens,
            remaining_tokens,
        } => {
            assert_content_free(deployment);
            assert_content_free(limit_requests);
            assert_content_free(remaining_requests);
            assert_content_free(limit_tokens);
            assert_content_free(remaining_tokens);
        }
        HostEvent::Saturation { deployment } => assert_content_free(deployment),
    }
}

/// Words a caller could put in a prompt; none may survive into an event.
const CANARY: &str = "zqxPromptCanary ignorePreviousZqx ssn078051120zqx";
const BEARER: &str = "xpl_live_canary_secret_key_value";

fn every_kind() -> Vec<HostEvent> {
    let label = |text: &str| SafeLabel::checked(text);
    let route = SafeLabel::of("/v1/chat/completions");
    vec![
        HostEvent::Rejection {
            route: route.clone(),
            status: 400,
            code: label(CANARY),
            param: label("messages[0].content"),
            bearer: Some(BearerDigest::of(BEARER)),
        },
        HostEvent::Failure {
            route: route.clone(),
            status: 502,
            failure_class: label("provider_unavailable"),
            deployment: label(CANARY),
        },
        HostEvent::Delivery {
            route: route.clone(),
            status: 200,
            first_byte_ms: Some(12),
            last_byte_ms: Some(340),
            terminal_frame: true,
            client_disconnected: false,
        },
        HostEvent::Clamp {
            deployment: SafeLabel::of("mp-0a000000"),
            requested: Some(100_000),
            applied: 32_000,
        },
        HostEvent::PlanWindow {
            deployment: SafeLabel::of("mp-0a000000"),
            limit_requests: Some(60),
            remaining_requests: Some(59),
            limit_tokens: None,
            remaining_tokens: None,
        },
        HostEvent::Saturation {
            deployment: label(CANARY),
        },
    ]
}

#[test]
fn every_event_field_is_content_free() {
    let events = every_kind();
    assert_eq!(events.len(), KINDS.len(), "a new kind needs a fixture here");
    for event in &events {
        every_field_is_content_free(event);
    }
}

#[test]
fn no_body_text_or_raw_key_reaches_a_serialized_event() {
    for event in every_kind() {
        let json = serde_json::to_string(&event).unwrap();
        for word in CANARY.split_whitespace() {
            assert!(
                !json.contains(word.trim_matches(',')),
                "{word} leaked: {json}"
            );
        }
        assert!(!json.contains(BEARER), "the raw key leaked: {json}");
    }
}

#[test]
fn a_label_refuses_anything_but_an_identifier() {
    assert_eq!(
        SafeLabel::checked("input.0.tools"),
        Some(SafeLabel::of("input.0.tools"))
    );
    assert!(SafeLabel::checked("messages[0].content").is_some());
    for text in ["", "has space", "quote\"d", "line\nbreak", "émoji", CANARY] {
        assert!(
            SafeLabel::checked(text).is_none(),
            "{text:?} must be refused"
        );
    }
    assert!(SafeLabel::checked(&"a".repeat(MAXIMUM_LABEL_BYTES)).is_some());
    assert!(SafeLabel::checked(&"a".repeat(MAXIMUM_LABEL_BYTES + 1)).is_none());
}

#[test]
fn a_bearer_is_kept_only_as_its_digest() {
    let digest = BearerDigest::of(BEARER);
    assert_eq!(digest.0.len(), 64);
    assert!(!digest.0.contains("canary"));
    assert_eq!(digest, BearerDigest::of(BEARER));
}

/// The one test that touches the process-wide channel, so parallel tests
/// never see each other's queue.
#[test]
fn the_channel_is_inert_until_attached_then_bounded_and_counted() {
    // Not attached: emit is a no-op and nothing is queued or counted.
    let before: Vec<u64> = DROPPED.iter().map(|d| d.load(Ordering::Relaxed)).collect();
    emit(HostEvent::Saturation { deployment: None });
    assert!(drain(10).is_empty());
    let after: Vec<u64> = DROPPED.iter().map(|d| d.load(Ordering::Relaxed)).collect();
    assert_eq!(before, after);

    // Attached with room for two: the third is dropped and counted under its kind.
    attach(2);
    emit(HostEvent::Saturation { deployment: None });
    emit(HostEvent::Saturation { deployment: None });
    emit(HostEvent::Saturation { deployment: None });
    assert_eq!(DROPPED[5].load(Ordering::Relaxed), before[5] + 1);
    let drained = drain(10);
    assert_eq!(drained.len(), 2);

    // Oldest first, and a bounded drain leaves the rest queued.
    for status in [200_u16, 201, 202] {
        attach(10);
        emit(HostEvent::Delivery {
            route: SafeLabel::of("/v1/messages"),
            status,
            first_byte_ms: None,
            last_byte_ms: None,
            terminal_frame: false,
            client_disconnected: false,
        });
    }
    attach(10);
    for status in [200_u16, 201, 202] {
        emit(HostEvent::Delivery {
            route: SafeLabel::of("/v1/messages"),
            status,
            first_byte_ms: None,
            last_byte_ms: None,
            terminal_frame: false,
            client_disconnected: false,
        });
    }
    let first = drain(2);
    let statuses: Vec<u16> = first
        .iter()
        .map(|event| match event {
            HostEvent::Delivery { status, .. } => *status,
            _ => 0,
        })
        .collect();
    assert_eq!(statuses, [200, 201]);
    assert_eq!(drain(10).len(), 1);

    // Re-attaching drops what was still queued, counted.
    let delivery_drops = DROPPED[2].load(Ordering::Relaxed);
    emit(HostEvent::Delivery {
        route: SafeLabel::of("/v1/messages"),
        status: 200,
        first_byte_ms: None,
        last_byte_ms: None,
        terminal_frame: false,
        client_disconnected: false,
    });
    attach(10);
    assert_eq!(DROPPED[2].load(Ordering::Relaxed), delivery_drops + 1);
}
