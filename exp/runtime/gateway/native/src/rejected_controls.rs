//! One same-rung redial without an optional sampling control the model refused.
//!
//! A rung forwards the caller's sampling controls (temperature, nucleus and
//! top-k sampling, stop sequences, penalties, seed, token probabilities) as its
//! dialect spells them. Some models refuse one of those fields outright, with a
//! client error whose sentence names it: Bedrock Converse answers "This model
//! doesn't support the temperature field. Remove temperature and try again.",
//! OpenAI answers "Unsupported parameter: 'temperature' is not supported with
//! this model.", Anthropic "`top_k` is not supported for this model.", Gemini
//! "Unknown name \"seed\" at 'generation_config': Cannot find field.". The
//! request is answerable without the field: the model samples with its own
//! default.
//!
//! When a dial fails before the provider opened a stream, with the generic
//! client-error class, and its sentence names exactly one field of the
//! [`CONTROLS`] allow-list that the dialed body actually carried, the waterfall
//! settles the refused dial (no output, unbilled, like every pre-output
//! failure) and re-dials the same rung once without that field. Nothing outside
//! the allow-list is ever removed: messages, tools, tool choice, structured
//! output, output limits and reasoning settings always reach the provider as
//! built. One request re-dials at most once for a refused control; a second
//! refusal surfaces as the provider's 400.
//!
//! A removed stop sequence is not lost: the rung's relay enforces the caller's
//! sequences itself (`stop_sequences`), as it does for wires with no stop field.
//! The caller reads every removal in `x-experiential-ignored-parameters`, as
//! `<field>->dropped(rejected_by_provider)` or, for stop sequences,
//! `stop->emulated(rejected_by_provider)`.
//!
//! Each worker remembers, per lane and reasoning mode, which controls the lane
//! refused, for [`MEMORY_TTL`] after it learned them and for at most
//! [`MEMORY_CAPACITY`] lanes (least recently used evicted first), so later
//! requests remove the field before the first dial instead of paying the
//! refused round trip. The reasoning mode is part of the key because some
//! models accept sampling only with reasoning off. The memory holds lane
//! identities and field names only, never request content.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::dialects::Dialect;
use crate::errors::{Failure, FailureClass};
use crate::metrics::METRICS;
use crate::param_attribution::valid_parameter_path;
use crate::waterfall::DeploymentWire;

/// How long a learned refusal applies before the lane is asked again.
const MEMORY_TTL: Duration = Duration::from_secs(60 * 60);

/// Most lanes (per reasoning mode) whose refusals one worker remembers.
const MEMORY_CAPACITY: usize = 4096;

/// One optional sampling control a dialect's payload may carry.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Control {
    /// The public request field the disclosure names.
    pub(crate) name: &'static str,
    /// The wire dialect whose payload carries the field.
    dialect: Dialect,
    /// Object keys from the payload root to the field's parent object.
    parent: &'static [&'static str],
    /// The field's key inside its parent object.
    key: &'static str,
    /// Every spelling a provider sentence may use for the field.
    spellings: &'static [&'static str],
    /// Sibling keys meaningful only beside this field, removed with it.
    companions: &'static [&'static str],
}

/// Build one allow-list row.
const fn control(
    name: &'static str,
    dialect: Dialect,
    parent: &'static [&'static str],
    key: &'static str,
    spellings: &'static [&'static str],
    companions: &'static [&'static str],
) -> Control {
    Control {
        name,
        dialect,
        parent,
        key,
        spellings,
        companions,
    }
}

const CHAT: Dialect = Dialect::OpenAiCompatible;
const RESPONSES: Dialect = Dialect::OpenAiResponses;
const MESSAGES: Dialect = Dialect::AnthropicMessages;
const GEMINI: Dialect = Dialect::GeminiGenerateContent;
const BEDROCK: Dialect = Dialect::BedrockConverseStream;
const GENERATION: &[&str] = &["generationConfig"];
const INFERENCE: &[&str] = &["inferenceConfig"];
const ADDITIONAL: &[&str] = &["additionalModelRequestFields"];

/// The only fields a refusal may remove: optional sampling preferences whose
/// absence leaves the model's own default in place. Nothing that changes what
/// the request asks for (messages, tools, tool choice, structured output,
/// output limits, reasoning) is listed, and nothing unlisted is ever removed.
pub(crate) const CONTROLS: &[Control] = &[
    control(
        "temperature",
        CHAT,
        &[],
        "temperature",
        &["temperature"],
        &[],
    ),
    control("top_p", CHAT, &[], "top_p", &["top_p"], &[]),
    control("top_k", CHAT, &[], "top_k", &["top_k"], &[]),
    control("min_p", CHAT, &[], "min_p", &["min_p"], &[]),
    control(
        "repetition_penalty",
        CHAT,
        &[],
        "repetition_penalty",
        &["repetition_penalty"],
        &[],
    ),
    control(
        "frequency_penalty",
        CHAT,
        &[],
        "frequency_penalty",
        &["frequency_penalty"],
        &[],
    ),
    control(
        "presence_penalty",
        CHAT,
        &[],
        "presence_penalty",
        &["presence_penalty"],
        &[],
    ),
    control("seed", CHAT, &[], "seed", &["seed"], &[]),
    control("stop", CHAT, &[], "stop", &["stop"], &[]),
    control(
        "logprobs",
        CHAT,
        &[],
        "logprobs",
        &["logprobs"],
        &["top_logprobs"],
    ),
    control(
        "top_logprobs",
        CHAT,
        &[],
        "top_logprobs",
        &["top_logprobs"],
        &[],
    ),
    control(
        "temperature",
        RESPONSES,
        &[],
        "temperature",
        &["temperature"],
        &[],
    ),
    control("top_p", RESPONSES, &[], "top_p", &["top_p"], &[]),
    control(
        "top_logprobs",
        RESPONSES,
        &[],
        "top_logprobs",
        &["top_logprobs"],
        &[],
    ),
    control(
        "temperature",
        MESSAGES,
        &[],
        "temperature",
        &["temperature"],
        &[],
    ),
    control("top_p", MESSAGES, &[], "top_p", &["top_p"], &[]),
    control("top_k", MESSAGES, &[], "top_k", &["top_k"], &[]),
    control(
        "stop",
        MESSAGES,
        &[],
        "stop_sequences",
        &["stop_sequences"],
        &[],
    ),
    control(
        "temperature",
        GEMINI,
        GENERATION,
        "temperature",
        &["temperature"],
        &[],
    ),
    control("top_p", GEMINI, GENERATION, "topP", &["topP", "top_p"], &[]),
    control("top_k", GEMINI, GENERATION, "topK", &["topK", "top_k"], &[]),
    control(
        "stop",
        GEMINI,
        GENERATION,
        "stopSequences",
        &["stopSequences", "stop_sequences"],
        &[],
    ),
    control(
        "frequency_penalty",
        GEMINI,
        GENERATION,
        "frequencyPenalty",
        &["frequencyPenalty", "frequency_penalty"],
        &[],
    ),
    control(
        "presence_penalty",
        GEMINI,
        GENERATION,
        "presencePenalty",
        &["presencePenalty", "presence_penalty"],
        &[],
    ),
    control("seed", GEMINI, GENERATION, "seed", &["seed"], &[]),
    control(
        "logprobs",
        GEMINI,
        GENERATION,
        "responseLogprobs",
        &["responseLogprobs", "response_logprobs"],
        &["logprobs"],
    ),
    control(
        "top_logprobs",
        GEMINI,
        GENERATION,
        "logprobs",
        &["logprobs"],
        &[],
    ),
    control(
        "temperature",
        BEDROCK,
        INFERENCE,
        "temperature",
        &["temperature"],
        &[],
    ),
    control("top_p", BEDROCK, INFERENCE, "topP", &["topP"], &[]),
    control(
        "stop",
        BEDROCK,
        INFERENCE,
        "stopSequences",
        &["stopSequences"],
        &[],
    ),
    control(
        "top_k",
        BEDROCK,
        ADDITIONAL,
        "top_k",
        &["top_k", "topK"],
        &[],
    ),
];

/// Sentence heads whose next token is the refused field (OpenAI family).
const NAMING_PREFIXES: [&str; 4] = [
    "Unsupported parameter: ",
    "Unknown parameter: ",
    "Unrecognized request argument supplied: ",
    // A field the model accepts only at its default ("Unsupported value:
    // 'temperature' does not support 0.2 with this model. Only the default
    // (1) value is supported."); removing it is that default.
    "Unsupported value: ",
];

/// Bedrock's phrase around the refused field ("doesn't support the X field").
const FIELD_PHRASES: [&str; 2] = ["doesn't support the ", "does not support the "];

/// Verdicts that, right after a sentence's leading field name, refuse the field itself.
const LEADING_VERDICTS: [&str; 5] = [
    " is not supported",
    " is deprecated",
    " is not allowed",
    " is not permitted",
    ": Extra inputs are not permitted",
];

/// The allow-list row of `dialect` whose field one provider sentence refuses:
/// the sentence names exactly one field, in a refusal shape this module
/// recognizes, with a spelling that row lists. `None` for every other
/// sentence, so an ambiguous, unrecognized or off-list verdict keeps its
/// ordinary meaning.
pub(crate) fn refused_field(dialect: Dialect, sentence: &str) -> Option<&'static Control> {
    let mut named = named_fields(sentence);
    named.sort();
    named.dedup();
    let [only] = named.as_slice() else {
        return None;
    };
    if !valid_parameter_path(only) {
        return None;
    }
    CONTROLS
        .iter()
        .find(|control| control.dialect == dialect && control.spellings.contains(&only.as_str()))
}

/// Every field name a recognized refusal sentence in `message` names.
fn named_fields(message: &str) -> Vec<String> {
    let mut named = Vec::new();
    for prefix in NAMING_PREFIXES {
        for (at, _) in message.match_indices(prefix) {
            let rest = &message[at + prefix.len()..];
            let Some((name, after)) = leading_name(rest) else {
                continue;
            };
            // A value verdict names the field only in its fixed shape.
            if prefix != "Unsupported value: " || after.starts_with(" does not support") {
                named.push(name);
            }
        }
    }
    for phrase in FIELD_PHRASES {
        for (at, _) in message.match_indices(phrase) {
            if let Some((name, after)) = leading_name(&message[at + phrase.len()..]) {
                if after.starts_with(" field") || after.starts_with(" parameter") {
                    named.push(name);
                }
            }
        }
    }
    if let Some((name, after)) = leading_name(message) {
        if LEADING_VERDICTS
            .iter()
            .any(|verdict| after.starts_with(verdict))
        {
            named.push(name);
        }
    }
    // Gemini's JSON decoder: `Unknown name "seed" at 'generation_config'`.
    for (at, _) in message.match_indices("Unknown name ") {
        if let Some((name, after)) = leading_name(&message[at + "Unknown name ".len()..]) {
            if after.starts_with(" at 'generation_config")
                || after.starts_with(" at 'generationConfig")
            {
                named.push(name);
            }
        }
    }
    named
}

/// The field name `text` opens with (quoted by `'`, `"` or a backtick, else a
/// bare `[A-Za-z0-9_.]` run) and the text after it; `None` when it opens with
/// neither.
fn leading_name(text: &str) -> Option<(String, &str)> {
    let first = text.chars().next()?;
    if matches!(first, '\'' | '"' | '`') {
        let inner = &text[1..];
        let end = inner.find(first)?;
        return Some((inner[..end].to_string(), &inner[end + 1..]));
    }
    let end = text
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
        .unwrap_or(text.len());
    let name = text[..end].trim_end_matches('.');
    (!name.is_empty()).then(|| (name.to_string(), &text[name.len()..]))
}

/// The structured body one wire dials: its payload, or its pre-serialized
/// body (a body-signing dialect) parsed back.
fn dialed_body(wire: &DeploymentWire) -> Option<Value> {
    match wire.upstream_body.as_deref() {
        Some(body) => serde_json::from_str(body).ok(),
        None => Some(wire.upstream_payload.clone()),
    }
}

/// The parent object of one control inside `body`, when present.
fn parent_mut<'a>(
    body: &'a mut Value,
    control: &Control,
) -> Option<&'a mut serde_json::Map<String, Value>> {
    let mut node = body;
    for key in control.parent {
        node = node.get_mut(*key)?;
    }
    node.as_object_mut()
}

/// Whether `body` carries this control with a value.
fn carries(body: &Value, control: &Control) -> bool {
    let mut node = body;
    for key in control.parent {
        let Some(child) = node.get(*key) else {
            return false;
        };
        node = child;
    }
    node.get(control.key).is_some_and(|value| !value.is_null())
}

/// Remove one control (and its companions) from `body`; returns the stop
/// sequences it carried, for the relay to enforce instead.
fn remove(body: &mut Value, control: &Control) -> Vec<String> {
    let Some(parent) = parent_mut(body, control) else {
        return Vec::new();
    };
    let removed = parent.shift_remove(control.key);
    for companion in control.companions {
        parent.shift_remove(*companion);
    }
    if control.name != "stop" {
        return Vec::new();
    }
    match removed {
        Some(Value::String(sequence)) => vec![sequence],
        Some(Value::Array(sequences)) => sequences
            .into_iter()
            .filter_map(|sequence| sequence.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// Remove `control` from an already-repaired payload of the same rung (the
/// replay repair keeps one per depth), so a later dial cannot resend it.
pub(crate) fn remove_from(payload: &mut Value, control: &Control) {
    if carries(payload, control) {
        remove(payload, control);
    }
}

/// The allow-listed control a pre-output client error refused on `wire`: the
/// caller's non-failover client-error class, whose relayed provider sentence
/// (`Failure::provider_detail`, read from the dialect's documented message
/// field) names exactly one field, an allow-list spelling of the wire's
/// dialect, present in the dialed body.
pub(crate) fn refused(failure: &Failure, wire: &DeploymentWire) -> Option<&'static Control> {
    if failure.failure_class != FailureClass::InvalidRequest || failure.failover_eligible {
        return None;
    }
    let control = refused_field(
        Dialect::from_str(&wire.dialect)?,
        failure.provider_detail.as_deref()?,
    )?;
    carries(&dialed_body(wire)?, control).then_some(control)
}

/// `wire` with every control of `controls` that its body carries removed, and
/// the removed controls; `None` when it carries none of them. A removed stop
/// sequence moves to the relay's own enforcement; a pre-serialized body is
/// re-serialized, and the dial signs the new bytes.
pub(crate) fn without(
    wire: &DeploymentWire,
    controls: &[&'static Control],
) -> Option<(DeploymentWire, Vec<&'static Control>)> {
    if controls.is_empty() {
        return None;
    }
    let mut body = dialed_body(wire)?;
    let present: Vec<&'static Control> = controls
        .iter()
        .copied()
        .filter(|control| carries(&body, control))
        .collect();
    if present.is_empty() {
        return None;
    }
    let mut result = wire.clone();
    for control in &present {
        for sequence in remove(&mut body, control) {
            if !result.stop_sequences.contains(&sequence) {
                result.stop_sequences.push(sequence);
            }
        }
    }
    if result.upstream_body.is_some() {
        result.upstream_body = Some(serde_json::to_string(&body).ok()?);
    } else {
        result.upstream_payload = body;
    }
    Some((result, present))
}

/// The `x-experiential-ignored-parameters` entry for one removed control.
pub(crate) fn disclosure(control: &Control) -> String {
    if control.name == "stop" {
        "stop->emulated(rejected_by_provider)".to_string()
    } else {
        format!("{}->dropped(rejected_by_provider)", control.name)
    }
}

/// Pointers to the reasoning settings each dialect's body may carry.
const REASONING_POINTERS: [&str; 7] = [
    "/reasoning_effort",
    "/reasoning/effort",
    "/thinking",
    "/output_config/effort",
    "/generationConfig/thinkingConfig",
    "/additionalModelRequestFields/thinking",
    "/additionalModelRequestFields/output_config",
];

/// The memory key of one lane in one reasoning mode: the deployment, its
/// endpoint and wire model, and the body's reasoning settings (a model may
/// refuse sampling only while it reasons). No credential or content.
fn lane_key(wire: &DeploymentWire) -> String {
    let body = dialed_body(wire).unwrap_or(Value::Null);
    let reasoning: Vec<Value> = REASONING_POINTERS
        .iter()
        .map(|pointer| body.pointer(pointer).cloned().unwrap_or(Value::Null))
        .collect();
    format!(
        "{}\n{}\n{}\n{}\n{}",
        wire.dialect,
        wire.deployment_id,
        wire.url,
        wire.model_id,
        json!(reasoning)
    )
}

/// One lane's learned refusals: when they were learned, when last used.
struct Learned {
    controls: Vec<&'static Control>,
    learned_at: Instant,
    last_used: Instant,
}

/// The per-worker memory of controls each lane refused.
#[derive(Default)]
pub(crate) struct RefusalMemory {
    lanes: Mutex<HashMap<String, Learned>>,
}

/// The process-wide memory.
pub(crate) static MEMORY: LazyLock<RefusalMemory> = LazyLock::new(RefusalMemory::default);

impl RefusalMemory {
    /// Remember that `wire`'s lane refused `control`, as of now.
    pub(crate) fn remember(&self, wire: &DeploymentWire, control: &'static Control) {
        let key = lane_key(wire);
        let now = Instant::now();
        let mut lanes = self
            .lanes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !lanes.contains_key(&key) && lanes.len() >= MEMORY_CAPACITY {
            lanes.retain(|_, learned| now.duration_since(learned.learned_at) <= MEMORY_TTL);
            if lanes.len() >= MEMORY_CAPACITY {
                let oldest = lanes
                    .iter()
                    .min_by_key(|(_, learned)| learned.last_used)
                    .map(|(key, _)| key.clone());
                if let Some(oldest) = oldest {
                    lanes.remove(&oldest);
                }
            }
        }
        let learned = lanes.entry(key).or_insert_with(|| Learned {
            controls: Vec::new(),
            learned_at: now,
            last_used: now,
        });
        if now.duration_since(learned.learned_at) > MEMORY_TTL {
            learned.controls.clear();
        }
        if !learned.controls.contains(&control) {
            learned.controls.push(control);
        }
        learned.learned_at = now;
        learned.last_used = now;
    }

    /// The unexpired controls `wire`'s lane refused; a hit counts as a use.
    pub(crate) fn recall(&self, wire: &DeploymentWire) -> Vec<&'static Control> {
        let key = lane_key(wire);
        let now = Instant::now();
        let mut lanes = self
            .lanes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match lanes.get_mut(&key) {
            Some(learned) if now.duration_since(learned.learned_at) <= MEMORY_TTL => {
                learned.last_used = now;
                learned.controls.clone()
            }
            Some(_) => {
                lanes.remove(&key);
                Vec::new()
            }
            None => Vec::new(),
        }
    }

    /// How many lanes are remembered.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lanes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .len()
    }
}

/// Count and log one dial that removed `controls`: `reactive` when this
/// request's own refusal taught it, else from the worker's memory. One
/// content-free operator line names the lane and the fields.
pub(crate) fn record(
    request_id: &str,
    wire: &DeploymentWire,
    controls: &[&Control],
    reactive: bool,
) {
    if reactive {
        METRICS.record_rejected_control_dropped();
    } else {
        METRICS.record_rejected_control_dropped_proactive();
    }
    let fields: Vec<&str> = controls.iter().map(|control| control.name).collect();
    let line = json!({
        "event": "rejected_control_dropped",
        "mode": if reactive { "reactive" } else { "proactive" },
        "fields": fields,
        "request_id": request_id,
        "provider": wire.provider,
        "deployment_id": wire.deployment_id,
    });
    eprintln!("exp-gateway-native: {line}");
}

#[cfg(test)]
#[path = "rejected_controls_tests.rs"]
mod tests;
