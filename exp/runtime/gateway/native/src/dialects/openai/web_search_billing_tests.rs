//! Provider-run web search billing for the OpenAI Responses dialect: the
//! normalizer counts the `web_search_call` items OpenAI bills per call and
//! stamps the count on the attempt's usage. The upstream is always streamed,
//! so this one path serves streaming and non-streaming callers alike.

use crate::dialects::{Dialect, Normalizer};
use crate::events::{Event, Usage};
use crate::sse::SseEvent;

fn frame(payload: serde_json::Value) -> SseEvent {
    SseEvent {
        event: None,
        data: payload.to_string(),
    }
}

/// Feed one hosted `web_search_call` item from start to done.
fn search_item(normalizer: &mut Normalizer, index: u32, action: Option<serde_json::Value>) {
    let id = format!("ws_{index}");
    normalizer
        .feed(&frame(serde_json::json!({
            "type": "response.output_item.added",
            "output_index": index,
            "item": {"id": id, "type": "web_search_call", "status": "in_progress"},
        })))
        .expect("item start normalizes");
    let mut item = serde_json::json!({"id": id, "type": "web_search_call", "status": "completed"});
    if let Some(action) = action {
        item["action"] = action;
    }
    normalizer
        .feed(&frame(serde_json::json!({
            "type": "response.output_item.done",
            "output_index": index,
            "item": item,
        })))
        .expect("item done normalizes");
}

fn terminal_usage(events: &[Event]) -> Usage {
    events
        .iter()
        .find_map(|event| match event {
            Event::Usage(usage) => Some(usage.clone()),
            _ => None,
        })
        .expect("terminal reports usage")
}

#[test]
fn completed_response_counts_only_billed_search_actions() {
    let mut normalizer = Normalizer::new(Dialect::OpenAiResponses);
    search_item(
        &mut normalizer,
        0,
        Some(serde_json::json!({"type": "search", "query": "weather"})),
    );
    search_item(
        &mut normalizer,
        1,
        Some(serde_json::json!({"type": "open_page", "url": "https://example.com"})),
    );
    search_item(
        &mut normalizer,
        2,
        Some(serde_json::json!({"type": "find_in_page", "pattern": "x"})),
    );
    // The preview tool's item carries no action: it is a search.
    search_item(&mut normalizer, 3, None);
    let events = normalizer
        .feed(&frame(serde_json::json!({
            "type": "response.completed",
            "response": {"status": "completed", "usage": {"input_tokens": 9000, "output_tokens": 40}},
        })))
        .expect("terminal normalizes");
    let usage = terminal_usage(&events);
    assert_eq!(usage.provider_web_search_calls, Some(2));
    assert_eq!(usage.input_tokens, Some(9000));
    assert!(matches!(events.last(), Some(Event::Completed)));
}

#[test]
fn a_response_without_searches_reports_no_count() {
    let mut normalizer = Normalizer::new(Dialect::OpenAiResponses);
    let events = normalizer
        .feed(&frame(serde_json::json!({
            "type": "response.completed",
            "response": {"status": "completed", "usage": {"input_tokens": 12, "output_tokens": 3}},
        })))
        .expect("terminal normalizes");
    let usage = terminal_usage(&events);
    assert_eq!(usage.provider_web_search_calls, None);
    let wire = serde_json::to_value(&usage).expect("usage serializes");
    assert!(wire.get("provider_web_search_calls").is_none());
}

#[test]
fn a_failed_terminal_still_reports_the_searches_it_ran() {
    let mut normalizer = Normalizer::new(Dialect::OpenAiResponses);
    search_item(
        &mut normalizer,
        0,
        Some(serde_json::json!({"type": "search", "query": "q"})),
    );
    let events = normalizer
        .feed(&frame(serde_json::json!({
            "type": "response.failed",
            "response": {
                "status": "failed",
                "error": {"code": "server_error", "message": "boom"},
                "usage": {"input_tokens": 50, "output_tokens": 0},
            },
        })))
        .expect("failed terminal normalizes");
    assert_eq!(terminal_usage(&events).provider_web_search_calls, Some(1));
}

#[test]
fn an_incomplete_terminal_reports_the_searches_it_ran() {
    let mut normalizer = Normalizer::new(Dialect::OpenAiResponses);
    for index in 0..3 {
        search_item(
            &mut normalizer,
            index,
            Some(serde_json::json!({"type": "search", "query": "q"})),
        );
    }
    let events = normalizer
        .feed(&frame(serde_json::json!({
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 50, "output_tokens": 5},
            },
        })))
        .expect("incomplete terminal normalizes");
    assert_eq!(terminal_usage(&events).provider_web_search_calls, Some(3));
}
