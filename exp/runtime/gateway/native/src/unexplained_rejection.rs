//! The operator line for a client-error response that explains nothing.
//!
//! A 4xx whose body yields no sentence the caller can be told, no specific
//! code token and no named parameter is filed as the generic "provider
//! rejected the request; verify the request fields" with nothing behind it.
//! Neither the caller nor the operator can then tell which of several very
//! different shapes the provider actually sent: an empty message, a body too
//! large to read within the bound, a non-JSON page from an edge proxy, an
//! envelope with only a family code, or a body that never arrived before the
//! read budget ran out. Each of those calls for a different fix (a matcher
//! that fails the request over, a larger read bound, a lane change), and a
//! lane can answer thousands of them a day while every row looks the same.
//!
//! This module records the response's SHAPE, never its content: the status,
//! the media type, how the bounded body read ended and how many bytes it saw,
//! whether the body parsed as a JSON document, the top-level envelope keys
//! (identifier-shaped ones only), the provider's code token when it passed the
//! code reader's identifier check, the length of the message field, and
//! whether the reasonless matcher fired. It is written once per such response
//! as a structured `exp-gateway-native:` line on standard error, the same
//! channel as the other provider-declared failure lines, and it never changes
//! the failure the caller receives.

use reqwest::header::{HeaderMap, CONTENT_TYPE};
use serde_json::{json, Value};

use crate::dialects::Dialect;
use crate::error_envelope::parse_error_document;
use crate::param_attribution::error_message_field;

/// How the bounded read of one error body ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ErrorBody {
    /// The whole body was read and is valid UTF-8 (possibly empty).
    Complete(String),
    /// The body exceeded the read bound; `bytes_seen` counts what had arrived
    /// when the read stopped, the chunk that crossed the bound included.
    Oversize { bytes_seen: usize },
    /// The whole body was read but is not UTF-8.
    NotUtf8 { bytes: usize },
    /// The read budget ran out before the body finished.
    TimedOut,
}

impl ErrorBody {
    /// The body text when it was read completely as UTF-8.
    pub(crate) fn text(&self) -> Option<&str> {
        match self {
            ErrorBody::Complete(text) => Some(text),
            ErrorBody::Oversize { .. } | ErrorBody::NotUtf8 { .. } | ErrorBody::TimedOut => None,
        }
    }

    fn outcome(&self) -> &'static str {
        match self {
            ErrorBody::Complete(text) if text.trim().is_empty() => "empty",
            ErrorBody::Complete(_) => "complete",
            ErrorBody::Oversize { .. } => "oversize",
            ErrorBody::NotUtf8 { .. } => "not_utf8",
            ErrorBody::TimedOut => "timed_out",
        }
    }

    fn bytes(&self) -> Option<usize> {
        match self {
            ErrorBody::Complete(text) => Some(text.len()),
            ErrorBody::Oversize { bytes_seen } => Some(*bytes_seen),
            ErrorBody::NotUtf8 { bytes } => Some(*bytes),
            ErrorBody::TimedOut => None,
        }
    }
}

/// Read at most `limit` bytes of one error response body.
pub(crate) async fn read_bounded(mut response: reqwest::Response, limit: usize) -> ErrorBody {
    let mut collected: Vec<u8> = Vec::new();
    while let Ok(Some(chunk)) = response.chunk().await {
        if collected.len() + chunk.len() > limit {
            return ErrorBody::Oversize {
                bytes_seen: collected.len() + chunk.len(),
            };
        }
        collected.extend_from_slice(&chunk);
    }
    match String::from_utf8(collected) {
        Ok(text) => ErrorBody::Complete(text),
        Err(error) => ErrorBody::NotUtf8 {
            bytes: error.as_bytes().len(),
        },
    }
}

/// Longest media type kept; a longer value is not a media type.
const MEDIA_TYPE_LIMIT: usize = 64;

/// The response's media type (`application/json`), lowercased and without
/// parameters, or `None` when absent or not shaped like a media type.
pub(crate) fn media_type(headers: &HeaderMap) -> Option<String> {
    let value = headers.get(CONTENT_TYPE)?.to_str().ok()?;
    let media = value.split(';').next()?.trim().to_ascii_lowercase();
    let shaped = !media.is_empty()
        && media.len() <= MEDIA_TYPE_LIMIT
        && media.contains('/')
        && media
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '+' | '-' | '_'));
    shaped.then_some(media)
}

/// Most envelope keys named in one line.
const ENVELOPE_KEY_LIMIT: usize = 8;

/// Longest envelope key named; a longer one is dropped, not cut.
const ENVELOPE_KEY_LENGTH: usize = 32;

/// The facts of one client error that relayed no detail.
pub(crate) struct Unexplained<'a> {
    pub dialect: Dialect,
    pub status: u16,
    /// The catalog's wire model id the request was dialed with.
    pub model: Option<&'a str>,
    pub media_type: Option<&'a str>,
    pub body: &'a ErrorBody,
    /// The provider's code token, already identifier-checked by the reader.
    pub code: Option<&'a str>,
    pub reasonless: bool,
}

/// Identifier-shaped top-level keys of one document, sorted and bounded.
/// Under an `error` object its keys are listed too, as `error.<key>`.
fn envelope_keys(value: &Value) -> Vec<String> {
    let identifier = |key: &str| {
        !key.is_empty()
            && key.len() <= ENVELOPE_KEY_LENGTH
            && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    let mut keys: Vec<String> = Vec::new();
    if let Some(object) = value.as_object() {
        keys.extend(object.keys().filter(|key| identifier(key)).cloned());
        if let Some(error) = object.get("error").and_then(Value::as_object) {
            keys.extend(
                error
                    .keys()
                    .filter(|key| identifier(key))
                    .map(|key| format!("error.{key}")),
            );
        }
    }
    keys.sort();
    keys.truncate(ENVELOPE_KEY_LIMIT);
    keys
}

/// The structured operator line for one unexplained client error.
pub(crate) fn line(facts: &Unexplained<'_>) -> Value {
    let document = facts.body.text().and_then(parse_error_document);
    let message_chars = document
        .as_ref()
        .and_then(|value| error_message_field(facts.dialect, value))
        .map(|message| message.trim().chars().count());
    json!({
        "event": "client_error_without_detail",
        "dialect": format!("{:?}", facts.dialect),
        "status": facts.status,
        "model": facts.model,
        "media_type": facts.media_type,
        "body_read": facts.body.outcome(),
        "body_bytes": facts.body.bytes(),
        "json": document.is_some(),
        "envelope_keys": document.as_ref().map(envelope_keys).unwrap_or_default(),
        "code": facts.code,
        "message_chars": message_chars,
        "reasonless": facts.reasonless,
    })
}

/// Write the operator line for one unexplained client error.
pub(crate) fn log(facts: &Unexplained<'_>) {
    eprintln!("exp-gateway-native: {}", line(facts));
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::header::HeaderValue;

    fn facts<'a>(body: &'a ErrorBody, code: Option<&'a str>) -> Unexplained<'a> {
        Unexplained {
            dialect: Dialect::OpenAiCompatible,
            status: 400,
            model: Some("vendor/model-x"),
            media_type: Some("application/json"),
            body,
            code,
            reasonless: false,
        }
    }

    #[test]
    fn an_empty_message_envelope_names_its_shape_not_its_content() {
        let body = ErrorBody::Complete(
            r#"{"code":400,"reason":"INVALID_REQUEST_BODY","message":"","metadata":{}}"#.into(),
        );
        let line = line(&facts(&body, None));
        assert_eq!(line["event"], "client_error_without_detail");
        assert_eq!(line["status"], 400);
        assert_eq!(line["model"], "vendor/model-x");
        assert_eq!(line["body_read"], "complete");
        assert_eq!(line["json"], true);
        assert_eq!(
            line["envelope_keys"],
            json!(["code", "message", "metadata", "reason"])
        );
        assert_eq!(line["message_chars"], 0);
        assert_eq!(line["reasonless"], false);
    }

    #[test]
    fn the_line_never_carries_the_body_text() {
        let secret = "prompt words the caller sent";
        let body = ErrorBody::Complete(
            json!({"error": {"message": secret, "type": "invalid_request_error"}}).to_string(),
        );
        let rendered = line(&facts(&body, None)).to_string();
        assert!(!rendered.contains("prompt words"), "{rendered}");
        let parsed: Value = serde_json::from_str(&rendered).expect("json line");
        assert_eq!(parsed["message_chars"], secret.chars().count());
        assert_eq!(
            parsed["envelope_keys"],
            json!(["error", "error.message", "error.type"])
        );
    }

    #[test]
    fn a_body_that_could_not_be_read_says_how_the_read_ended() {
        for (body, outcome, bytes) in [
            (
                ErrorBody::Oversize { bytes_seen: 20_000 },
                "oversize",
                json!(20_000),
            ),
            (ErrorBody::NotUtf8 { bytes: 12 }, "not_utf8", json!(12)),
            (ErrorBody::TimedOut, "timed_out", Value::Null),
            (ErrorBody::Complete("  ".into()), "empty", json!(2)),
        ] {
            let line = line(&facts(&body, None));
            assert_eq!(line["body_read"], outcome);
            assert_eq!(line["body_bytes"], bytes);
            assert_eq!(line["json"], false);
            assert_eq!(line["envelope_keys"], json!([]));
            assert_eq!(line["message_chars"], Value::Null);
        }
    }

    #[test]
    fn a_non_json_page_and_odd_keys_are_reported_without_their_text() {
        let body = ErrorBody::Complete("<html><body>400 Bad Request</body></html>".into());
        let line = line(&facts(&body, Some("bad_request")));
        assert_eq!(line["json"], false);
        assert_eq!(line["code"], "bad_request");
        let mut object = serde_json::Map::new();
        object.insert("ok".into(), json!(false));
        object.insert("has space".into(), json!(1));
        object.insert("x".repeat(40), json!(1));
        let body = ErrorBody::Complete(Value::Object(object).to_string());
        assert_eq!(line_keys(&body), json!(["ok"]));
    }

    fn line_keys(body: &ErrorBody) -> Value {
        line(&facts(body, None))["envelope_keys"].clone()
    }

    #[test]
    fn media_type_keeps_only_a_media_type() {
        let mut headers = HeaderMap::new();
        assert_eq!(media_type(&headers), None);
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("Application/JSON; charset=utf-8"),
        );
        assert_eq!(media_type(&headers).as_deref(), Some("application/json"));
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("not a media type"));
        assert_eq!(media_type(&headers), None);
    }
}
