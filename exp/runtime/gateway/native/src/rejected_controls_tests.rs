//! Unit tests for `rejected_controls`: which provider sentences name a refused
//! sampling field, which fields the allow-list lets a refusal remove, how a
//! wire is rebuilt without them, and the per-lane memory.

use std::collections::HashMap;

use serde_json::{json, Value};

use super::*;
use crate::upstream::transport_failure;

/// A Bedrock Converse rung whose signed body carries every Converse sampling field.
fn bedrock_wire(deployment_id: &str) -> DeploymentWire {
    let body = json!({
        "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        "inferenceConfig": {
            "maxTokens": 256,
            "temperature": 0.2,
            "topP": 0.9,
            "stopSequences": ["END"],
        },
        "additionalModelRequestFields": {"top_k": 40},
        "toolConfig": {"tools": [{"toolSpec": {"name": "f"}}]},
    });
    DeploymentWire {
        dialect: "bedrock_converse_stream".to_string(),
        url: format!("https://bedrock.example/model/{deployment_id}/converse-stream"),
        upstream_payload: Value::Null,
        upstream_body: Some(body.to_string()),
        ..chat_wire(deployment_id, json!({}))
    }
}

/// An OpenAI-compatible rung dialing `payload`.
fn chat_wire(deployment_id: &str, payload: Value) -> DeploymentWire {
    DeploymentWire {
        native_tool_translation: Default::default(),
        provider: "openai".to_string(),
        deployment_id: deployment_id.to_string(),
        exact_model_id: "fixture-model".into(),
        dialect: "openai_compatible".to_string(),
        url: format!("https://api.example/{deployment_id}/v1/chat/completions"),
        headers: HashMap::new(),
        model_id: "fixture-model".to_string(),
        billing_customer_managed: false,
        tenant_origin: false,
        explicit_cache: false,
        automatic_cache: false,
        automatic_cache_written_tokens: None,
        timeout_seconds: 10.0,
        upstream_payload: payload,
        upstream_body: None,
        fireworks_reasoning_route_sha256: None,
        hunyuan_reasoning_route_sha256: None,
        reasoning_output_exposed: false,
        reasoning_output_hidden: false,
        stop_sequences: Vec::new(),
        serialize_tool_calls: false,
        cache_writes_within_reads: false,
        image_output: false,
        idempotency_key: format!("op-{deployment_id}"),
        time_to_first_byte_base_seconds: None,
        time_to_first_byte_seconds_per_million_input_tokens: None,
        time_to_first_token_base_seconds: None,
        throttle_redial_budget: 0,
        throttle_redial: None,
        failover_only_on: None,
        zdr_constrained: false,
        code_assist_envelope: false,
        capture_logprobs: false,
        rung_family: None,
    }
}

/// A chat payload carrying every chat sampling field beside semantic fields.
fn sampled_chat() -> Value {
    json!({
        "model": "fixture-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": "auto",
        "response_format": {"type": "json_object"},
        "max_tokens": 64,
        "reasoning_effort": "low",
        "temperature": 0.3,
        "top_p": 0.8,
        "stop": ["END", "STOP"],
        "seed": 7,
        "logprobs": true,
        "top_logprobs": 3,
        "frequency_penalty": 0.1,
        "presence_penalty": 0.2,
        "stream": true,
    })
}

/// The 400 one provider answered, classified as the data plane files it.
fn refusal(dialect: Dialect, body: &str) -> Failure {
    transport_failure(Some(400)).with_provider_detail(crate::param_attribution::rejected_detail(
        dialect,
        body,
        &[],
    ))
}

fn bedrock_body(message: &str) -> String {
    json!({ "message": message }).to_string()
}

fn openai_body(message: &str) -> String {
    json!({"error": {"message": message, "type": "invalid_request_error", "param": null}})
        .to_string()
}

#[test]
fn bedrock_sentences_name_temperature_top_p_and_stop_sequences() {
    let wire = bedrock_wire("ergo-fields");
    for (field, name) in [
        ("temperature", "temperature"),
        ("topP", "top_p"),
        ("stopSequences", "stop"),
    ] {
        let body = bedrock_body(&format!(
            "This model doesn't support the {field} field. Remove {field} and try again."
        ));
        // The sentence crosses as the relayed provider detail, unmasked.
        let detail =
            crate::param_attribution::rejected_detail(Dialect::BedrockConverseStream, &body, &[])
                .expect("a relayed sentence");
        let row = refused_field(Dialect::BedrockConverseStream, &detail).expect("allow-listed");
        assert!(row.spellings.contains(&field));
        let control = refused(&refusal(Dialect::BedrockConverseStream, &body), &wire)
            .expect("an allow-listed field the signed body carried");
        assert_eq!(control.name, name);
    }
    // Converse's model-specific top-k rides the additional fields.
    let body = bedrock_body("This model does not support the top_k parameter.");
    let control = refused(&refusal(Dialect::BedrockConverseStream, &body), &wire).unwrap();
    assert_eq!(control.name, "top_k");
}

#[test]
fn openai_unsupported_and_unknown_parameter_sentences_name_the_field() {
    let wire = chat_wire("openai-fields", sampled_chat());
    for (message, name) in [
        (
            "Unsupported parameter: 'temperature' is not supported with this model.",
            "temperature",
        ),
        ("Unknown parameter: 'seed'.", "seed"),
        ("Unrecognized request argument supplied: top_p", "top_p"),
        (
            "Unsupported value: 'temperature' does not support 0.3 with this model. Only the default (1) value is supported.",
            "temperature",
        ),
        ("`frequency_penalty` is not supported for this model.", "frequency_penalty"),
        ("presence_penalty: Extra inputs are not permitted", "presence_penalty"),
        ("Unsupported parameter: 'logprobs' is not supported with this model.", "logprobs"),
    ] {
        let failure = refusal(Dialect::OpenAiCompatible, &openai_body(message));
        assert_eq!(refused(&failure, &wire).map(|c| c.name), Some(name), "{message}");
    }
}

#[test]
fn anthropic_and_gemini_sentences_name_their_fields() {
    let messages = DeploymentWire {
        dialect: "anthropic_messages".to_string(),
        ..chat_wire(
            "messages-fields",
            json!({"model": "m", "messages": [], "top_k": 5, "stop_sequences": ["X"]}),
        )
    };
    let body = json!({"type": "error", "error": {"type": "invalid_request_error",
        "message": "`top_k` is not supported for this model."}})
    .to_string();
    let failure = refusal(Dialect::AnthropicMessages, &body);
    assert_eq!(refused(&failure, &messages).unwrap().name, "top_k");

    let gemini = DeploymentWire {
        dialect: "gemini_generate_content".to_string(),
        ..chat_wire(
            "gemini-fields",
            json!({"contents": [], "generationConfig": {"seed": 3, "topK": 4}}),
        )
    };
    let body = json!({"error": {"code": 400, "status": "INVALID_ARGUMENT",
        "message": "Invalid JSON payload received. Unknown name \"seed\" at 'generation_config': Cannot find field."}})
    .to_string();
    let failure = refusal(Dialect::GeminiGenerateContent, &body);
    assert_eq!(refused(&failure, &gemini).unwrap().name, "seed");
}

#[test]
fn a_field_off_the_allow_list_or_an_ambiguous_sentence_is_never_removed() {
    let wire = chat_wire("semantic-fields", sampled_chat());
    for message in [
        // Named, but semantic or not a sampling control.
        "Unsupported parameter: 'reasoning_effort' is not supported with this model.",
        "Unsupported parameter: 'response_format' is not supported with this model.",
        "Unsupported parameter: 'tools' is not supported with this model.",
        "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
        "Unknown parameter: 'tool_choice'.",
        "Unknown parameter: 'stream_options.continuous_usage_stats'.",
        // Not a refusal sentence the module recognizes.
        "reasoning_effort none is not supported for this model",
        // Two fields named: which one to remove is the caller's choice.
        "`temperature` and `top_p` cannot both be specified for this model. Please use only one.",
        "Unknown parameter: 'temperature'. Unknown parameter: 'top_p'.",
        // A value out of range on a model that accepts the field.
        "Invalid value for 'temperature': must be between 0 and 2.",
    ] {
        let failure = refusal(Dialect::OpenAiCompatible, &openai_body(message));
        assert!(refused(&failure, &wire).is_none(), "{message}");
    }
    // A field the body never carried is the lane's addition, not ours.
    let bare = chat_wire("bare", json!({"model": "m", "messages": []}));
    let failure = refusal(
        Dialect::OpenAiCompatible,
        &openai_body("Unsupported parameter: 'temperature' is not supported with this model."),
    );
    assert!(refused(&failure, &bare).is_none());
    // Only the generic client-error class qualifies.
    let mut throttled = failure.clone();
    throttled.failure_class = FailureClass::Throttled;
    assert!(refused(&throttled, &wire).is_none());
}

#[test]
fn a_bedrock_body_is_rebuilt_without_the_controls_and_keeps_everything_else() {
    let wire = bedrock_wire("ergo-rebuild");
    let controls: Vec<&'static Control> = ["temperature", "top_p", "stop", "top_k"]
        .iter()
        .map(|name| {
            CONTROLS
                .iter()
                .find(|c| c.dialect == Dialect::BedrockConverseStream && c.name == *name)
                .unwrap()
        })
        .collect();
    let (rebuilt, removed) = without(&wire, &controls).expect("all four are carried");
    assert_eq!(removed.len(), 4);
    assert!(
        rebuilt.upstream_payload.is_null(),
        "the wire stays body-signed"
    );
    let body: Value = serde_json::from_str(rebuilt.upstream_body.as_deref().unwrap()).unwrap();
    assert_eq!(body["inferenceConfig"], json!({"maxTokens": 256}));
    assert_eq!(body["additionalModelRequestFields"], json!({}));
    assert_eq!(body["messages"][0]["content"][0]["text"], "hi");
    assert_eq!(body["toolConfig"]["tools"][0]["toolSpec"]["name"], "f");
    // The relay enforces the removed stop sequence itself.
    assert_eq!(rebuilt.stop_sequences, ["END"]);
    assert_eq!(
        removed.iter().map(|c| disclosure(c)).collect::<Vec<_>>(),
        [
            "temperature->dropped(rejected_by_provider)",
            "top_p->dropped(rejected_by_provider)",
            "stop->emulated(rejected_by_provider)",
            "top_k->dropped(rejected_by_provider)",
        ]
    );
    // Nothing carried, nothing rebuilt.
    let (_, ordinary) = without(&rebuilt, &controls).map_or((None, 0), |(w, r)| (Some(w), r.len()));
    assert_eq!(ordinary, 0);
}

#[test]
fn removing_logprobs_takes_its_top_logprobs_and_keeps_semantic_fields() {
    let wire = chat_wire("chat-logprobs", sampled_chat());
    let logprobs = CONTROLS
        .iter()
        .find(|c| c.dialect == Dialect::OpenAiCompatible && c.name == "logprobs")
        .unwrap();
    let stop = CONTROLS
        .iter()
        .find(|c| c.dialect == Dialect::OpenAiCompatible && c.name == "stop")
        .unwrap();
    let (rebuilt, _) = without(&wire, &[logprobs, stop]).unwrap();
    let payload = &rebuilt.upstream_payload;
    assert!(payload.get("logprobs").is_none());
    assert!(payload.get("top_logprobs").is_none());
    assert!(payload.get("stop").is_none());
    assert_eq!(rebuilt.stop_sequences, ["END", "STOP"]);
    for kept in [
        "messages",
        "tools",
        "tool_choice",
        "response_format",
        "max_tokens",
        "reasoning_effort",
        "temperature",
        "seed",
    ] {
        assert_eq!(payload[kept], sampled_chat()[kept], "{kept}");
    }
}

#[test]
fn the_memory_is_per_lane_and_per_reasoning_mode() {
    let memory = RefusalMemory::default();
    let low = chat_wire("memory-lane", sampled_chat());
    let temperature = refused(
        &refusal(
            Dialect::OpenAiCompatible,
            &openai_body("Unsupported parameter: 'temperature' is not supported with this model."),
        ),
        &low,
    )
    .unwrap();
    memory.remember(&low, temperature);
    memory.remember(&low, temperature);
    assert_eq!(memory.recall(&low), [temperature]);
    assert_eq!(memory.len(), 1);
    // The same lane with reasoning off may accept sampling: asked afresh.
    let mut none = sampled_chat();
    none["reasoning_effort"] = json!("none");
    assert!(memory.recall(&chat_wire("memory-lane", none)).is_empty());
    // Another lane learns nothing from this one.
    assert!(memory
        .recall(&chat_wire("memory-other", sampled_chat()))
        .is_empty());
}
