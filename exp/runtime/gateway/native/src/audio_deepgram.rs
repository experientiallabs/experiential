//! Deepgram transcription answers rendered onto the OpenAI audio wire.
//!
//! A Deepgram pre-recorded `/listen` answer is one JSON shape whatever the
//! caller asked for: `{metadata: {duration, ...}, results: {channels:
//! [{alternatives: [{transcript, words: [{word, start, end,
//! punctuated_word}]}], detected_language?}]}}`. The gateway bills
//! `metadata.duration` (bounded by the admitted upload, exactly like the OpenAI
//! duration meter) and renders the caller's OpenAI `response_format` from the
//! first channel's best alternative: `json` is the transcript with an
//! OpenAI-shaped duration usage, `text` the bare transcript, and
//! `verbose_json` the transcript with its duration and word timestamps
//! (Deepgram's smart-formatted `punctuated_word` when present).

use serde_json::{json, Map, Value};

use crate::errors::Failure;
use crate::events::Usage;
use crate::route_audio::malformed;

/// The wire dialect admission names a Deepgram audio rung by.
pub(crate) const DEEPGRAM_AUDIO_DIALECT: &str = "deepgram_audio";

/// Validate one Deepgram transcription answer, bill its metered seconds
/// through `meter`, and render the caller's response format.
pub(crate) fn deepgram_transcription(
    payload: Value,
    response_format: Option<&str>,
    meter: impl Fn(f64) -> Result<Usage, Failure>,
) -> Result<(Vec<u8>, String, Usage), Failure> {
    let seconds = payload
        .pointer("/metadata/duration")
        .and_then(Value::as_f64)
        .ok_or_else(|| malformed("transcription response omitted its metered duration"))?;
    let channel = payload
        .pointer("/results/channels/0")
        .and_then(Value::as_object)
        .ok_or_else(|| malformed("transcription response omitted its channel"))?;
    let alternative = channel
        .get("alternatives")
        .and_then(|alternatives| alternatives.get(0))
        .and_then(Value::as_object)
        .ok_or_else(|| malformed("transcription response omitted its transcript"))?;
    let text = alternative
        .get("transcript")
        .and_then(Value::as_str)
        .ok_or_else(|| malformed("transcription response omitted its transcript"))?;
    let usage = meter(seconds)?;
    let rendered = match response_format.unwrap_or("json") {
        "text" => {
            return Ok((
                text.as_bytes().to_vec(),
                "text/plain; charset=utf-8".to_string(),
                usage,
            ))
        }
        "verbose_json" => json!({
            "task": "transcribe",
            "language": channel.get("detected_language").cloned().unwrap_or(Value::Null),
            "duration": seconds,
            "text": text,
            "words": words(alternative),
        }),
        _ => json!({"text": text, "usage": {"type": "duration", "seconds": seconds}}),
    };
    let body = serde_json::to_vec(&rendered)
        .map_err(|_| malformed("transcription response is not JSON"))?;
    Ok((body, "application/json".to_string(), usage))
}

/// The alternative's words as OpenAI word timestamps, spelled as Deepgram's
/// smart formatting printed them in the transcript.
fn words(alternative: &Map<String, Value>) -> Vec<Value> {
    alternative
        .get("words")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .map(|entry| {
                    json!({
                        "word": entry
                            .get("punctuated_word")
                            .or_else(|| entry.get("word"))
                            .cloned()
                            .unwrap_or(Value::Null),
                        "start": entry.get("start").cloned().unwrap_or(Value::Null),
                        "end": entry.get("end").cloned().unwrap_or(Value::Null),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "audio_deepgram_tests.rs"]
mod tests;
