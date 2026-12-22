//! One parse of the control plane's admission reply for the text surfaces
//! (chat, Responses, Messages, generateContent).
//!
//! The reply is read straight into the typed [`Admission`]; only a reply that
//! is not an admission (an escalation, or wire-contract drift) is read again
//! as a plain value, so the common path never builds and then copies a
//! generic tree of a multi-megabyte prompt.
//!
//! A route whose rungs share one built provider payload carries it once: the
//! first rung holds `upstream_payload`, and each later rung names that rung's
//! index in `upstream_payload_from`. [`Admission::share_payloads`] points
//! every such rung at the one parsed payload, so each rung still dispatches
//! exactly the bytes its own payload would serialize to.

use serde_json::{json, Value};

use crate::admission::Admission;

/// The outcome of parsing one admission reply.
pub(crate) enum ParsedAdmission {
    /// A complete admission with every shared payload resolved.
    Admitted(Box<Admission>),
    /// The control plane escalated: no request row exists.
    Escalated(String),
    /// The request was accepted but its reply breaks the wire contract; the
    /// value carries at least the `request_id` to abandon.
    Drift(Value),
    /// The reply is not JSON at all.
    Malformed,
}

/// Parse one admission reply once, resolving shared payloads.
pub(crate) fn parse_admission(text: &str) -> ParsedAdmission {
    match serde_json::from_str::<Admission>(text) {
        Ok(mut admission) => {
            if admission.share_payloads() {
                ParsedAdmission::Admitted(Box::new(admission))
            } else {
                ParsedAdmission::Drift(json!({"request_id": admission.request_id}))
            }
        }
        Err(_) => match serde_json::from_str::<Value>(text) {
            Err(_) => ParsedAdmission::Malformed,
            Ok(value) => match value.get("escalate") {
                Some(reason) => {
                    ParsedAdmission::Escalated(reason.as_str().unwrap_or_default().to_string())
                }
                None => ParsedAdmission::Drift(value),
            },
        },
    }
}

impl Admission {
    /// Point every rung that names an earlier rung's payload at that payload.
    ///
    /// Returns false (wire-contract drift) when a reference does not name an
    /// earlier rung holding a structured payload, or the referring rung also
    /// carries a payload or a pre-serialized body of its own.
    pub(crate) fn share_payloads(&mut self) -> bool {
        for index in 0..self.route.len() {
            let Some(from) = self.route[index].upstream_payload_from.take() else {
                continue;
            };
            let wire = &self.route[index];
            if from >= index
                || !wire.upstream_payload.is_null()
                || wire.upstream_body.is_some()
                || !self.route[from].upstream_payload.is_object()
            {
                return false;
            }
            self.route[index].upstream_payload = self.route[from].upstream_payload.clone();
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn rung(id: &str, payload: Option<Value>, from: Option<usize>) -> Value {
        let mut rung = json!({
            "provider": "anthropic",
            "upstream": "anthropic",
            "deployment_id": id,
            "dialect": "anthropic_messages",
            "url": "https://api.anthropic.com/v1/messages",
            "headers": {"x-api-key": id},
            "model_id": "claude",
            "timeout_seconds": 60.0,
            "idempotency_key": id,
        });
        if let Some(payload) = payload {
            rung["upstream_payload"] = payload;
        }
        if let Some(from) = from {
            rung["upstream_payload_from"] = json!(from);
        }
        rung
    }

    fn reply(route: Vec<Value>) -> String {
        json!({
            "request_id": "req",
            "alias": "a",
            "alias_revision_id": "r",
            "stream": true,
            "include_usage": true,
            "exact_model_id": "e",
            "route_reason": "direct",
            "route": route,
            "maximum_total_attempts": 3,
            "maximum_same_deployment_attempts": 1,
        })
        .to_string()
    }

    fn admitted(text: &str) -> Admission {
        match parse_admission(text) {
            ParsedAdmission::Admitted(admission) => *admission,
            _ => panic!("expected an admission"),
        }
    }

    #[test]
    fn a_shared_payload_is_parsed_once_and_sent_by_every_rung_that_names_it() {
        let payload = json!({"model": "claude", "messages": [{"role": "user", "content": "hi"}]});
        let other = json!({"model": "claude", "max_tokens": 9});
        let admission = admitted(&reply(vec![
            rung("a", Some(payload.clone()), None),
            rung("b", None, Some(0)),
            rung("c", Some(other.clone()), None),
            rung("d", None, Some(0)),
        ]));
        let route = &admission.route;
        assert_eq!(*route[0].upstream_payload, payload);
        assert_eq!(*route[2].upstream_payload, other);
        assert!(Arc::ptr_eq(
            &route[0].upstream_payload,
            &route[1].upstream_payload
        ));
        assert!(Arc::ptr_eq(
            &route[0].upstream_payload,
            &route[3].upstream_payload
        ));
        // Each rung serializes exactly the payload it was admitted with.
        let sent: Vec<String> = route
            .iter()
            .map(|wire| serde_json::to_string(&wire.upstream_payload).unwrap())
            .collect();
        assert_eq!(sent[1], payload.to_string());
        assert_eq!(sent[3], payload.to_string());
        assert!(route
            .iter()
            .all(|wire| wire.upstream_payload_from.is_none()));
    }

    #[test]
    fn a_reference_that_is_not_an_earlier_structured_payload_is_drift() {
        for route in [
            vec![rung("a", None, Some(0))],
            vec![rung("a", Some(json!({})), None), rung("b", None, Some(1))],
            vec![
                rung("a", Some(json!({})), None),
                rung("b", Some(json!({})), Some(0)),
            ],
            vec![rung("a", None, None), rung("b", None, Some(0))],
        ] {
            match parse_admission(&reply(route)) {
                ParsedAdmission::Drift(value) => assert_eq!(value["request_id"], "req"),
                _ => panic!("expected drift"),
            }
        }
    }

    #[test]
    fn escalation_drift_and_garbage_keep_their_dispositions() {
        assert!(matches!(
            parse_admission(r#"{"escalate":"unsupported"}"#),
            ParsedAdmission::Escalated(reason) if reason == "unsupported"
        ));
        assert!(matches!(
            parse_admission(r#"{"request_id":"req","route":7}"#),
            ParsedAdmission::Drift(value) if value["request_id"] == "req"
        ));
        assert!(matches!(
            parse_admission("not json"),
            ParsedAdmission::Malformed
        ));
    }
}
