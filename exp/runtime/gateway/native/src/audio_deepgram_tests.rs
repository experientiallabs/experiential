//! Unit tests for rendering Deepgram transcription answers.

use super::*;
use crate::events::BilledUnits;

fn answer() -> Value {
    json!({
        "metadata": {"request_id": "r", "duration": 4.1039376, "channels": 1},
        "results": {"channels": [{
            "alternatives": [{
                "transcript": "Hello there.",
                "confidence": 0.99,
                "words": [
                    {"word": "hello", "start": 0.24, "end": 0.64, "confidence": 0.9,
                     "punctuated_word": "Hello"},
                    {"word": "there", "start": 0.64, "end": 0.96, "confidence": 0.9,
                     "punctuated_word": "there."},
                ],
                "paragraphs": {"paragraphs": [{"sentences": [
                    {"text": "Hello there.", "start": 0.24, "end": 0.96},
                ]}]},
            }],
            "detected_language": "en",
        }]},
    })
}

fn answer_without_detection() -> Value {
    let mut plain = answer();
    plain["results"]["channels"][0]
        .as_object_mut()
        .expect("channel")
        .remove("detected_language");
    plain
}

#[test]
fn the_requested_language_is_read_from_the_rung_endpoint() {
    let url = "https://api.deepgram.com/v1/listen?model=nova-3&smart_format=true&language=en-US";
    assert_eq!(requested_language(url).as_deref(), Some("en-US"));
    assert_eq!(
        requested_language("https://api.deepgram.com/v1/listen?model=nova-3"),
        None
    );
}

fn seconds_meter(seconds: f64) -> Result<Usage, Failure> {
    Ok(Usage {
        billed_units: Some(BilledUnits {
            kind: "audio_second".to_string(),
            variant: String::new(),
            quantity_milli: (seconds * 1000.0).ceil() as u64,
            input_quantity_milli: None,
        }),
        ..Usage::default()
    })
}

#[test]
fn json_bills_metadata_duration_and_carries_an_openai_duration_usage() {
    let (body, content_type, usage) =
        deepgram_transcription(answer(), None, None, seconds_meter).expect("valid");
    assert_eq!(content_type, "application/json");
    let rendered: Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(
        rendered,
        json!({"text": "Hello there.", "usage": {"type": "duration", "seconds": 4.1039376}})
    );
    assert_eq!(usage.billed_units.expect("units").quantity_milli, 4_104);
}

#[test]
fn text_and_verbose_json_render_from_the_one_answer() {
    let (text, content_type, _) =
        deepgram_transcription(answer(), Some("text"), None, seconds_meter).expect("valid");
    assert_eq!(text, b"Hello there.");
    assert!(content_type.starts_with("text/plain"));
    let (verbose, _, _) =
        deepgram_transcription(answer(), Some("verbose_json"), None, seconds_meter).expect("valid");
    let rendered: Value = serde_json::from_slice(&verbose).expect("json");
    assert_eq!(rendered["task"], "transcribe");
    assert_eq!(rendered["language"], "en");
    assert_eq!(rendered["duration"], 4.1039376);
    assert_eq!(
        rendered["segments"],
        json!([{"id": 0, "seek": 0, "start": 0.24, "end": 0.96, "text": "Hello there.",
                "tokens": [], "temperature": 0.0, "avg_logprob": 0.0,
                "compression_ratio": 0.0, "no_speech_prob": 0.0}])
    );
    assert_eq!(
        rendered["words"],
        json!([
            {"word": "Hello", "start": 0.24, "end": 0.64},
            {"word": "there.", "start": 0.64, "end": 0.96},
        ])
    );
}

#[test]
fn verbose_json_without_detection_or_formatting_falls_back() {
    let mut plain = answer();
    let channel = plain
        .pointer_mut("/results/channels/0")
        .and_then(Value::as_object_mut)
        .expect("channel");
    channel.remove("detected_language");
    channel["alternatives"][0]
        .as_object_mut()
        .expect("alternative")
        .remove("paragraphs");
    for word in channel["alternatives"][0]["words"]
        .as_array_mut()
        .expect("words")
    {
        word.as_object_mut()
            .expect("word")
            .remove("punctuated_word");
    }
    let (verbose, _, _) =
        deepgram_transcription(plain, Some("verbose_json"), Some("de"), seconds_meter)
            .expect("valid");
    let rendered: Value = serde_json::from_slice(&verbose).expect("json");
    assert_eq!(rendered["language"], "de");
    assert_eq!(rendered["words"][0]["word"], "hello");
    assert_eq!(
        rendered["segments"],
        json!([{"id": 0, "seek": 0, "start": 0.0, "end": 4.1039376, "text": "Hello there.",
                "tokens": [], "temperature": 0.0, "avg_logprob": 0.0,
                "compression_ratio": 0.0, "no_speech_prob": 0.0}])
    );
    let (default, _, _) = deepgram_transcription(
        answer_without_detection(),
        Some("verbose_json"),
        None,
        seconds_meter,
    )
    .expect("valid");
    let rendered: Value = serde_json::from_slice(&default).expect("json");
    assert_eq!(rendered["language"], "en");
}

#[test]
fn an_answer_without_transcript_or_duration_is_malformed_and_the_meter_bounds_it() {
    let mut no_duration = answer();
    no_duration["metadata"]
        .as_object_mut()
        .expect("metadata")
        .remove("duration");
    assert!(deepgram_transcription(no_duration, None, None, seconds_meter).is_err());
    let mut no_channels = answer();
    no_channels["results"]["channels"] = json!([]);
    assert!(deepgram_transcription(no_channels, None, None, seconds_meter).is_err());
    let mut no_text = answer();
    no_text["results"]["channels"][0]["alternatives"][0]
        .as_object_mut()
        .expect("alternative")
        .remove("transcript");
    assert!(deepgram_transcription(no_text, None, None, seconds_meter).is_err());
    let refused = deepgram_transcription(answer(), None, None, |_| {
        Err(malformed(
            "transcription meter exceeds the admitted audio duration",
        ))
    });
    assert!(refused.is_err());
}
