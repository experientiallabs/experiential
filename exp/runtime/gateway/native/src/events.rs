//! Provider-neutral stream events, the Rust mirror of `GatewayEvent`.
//!
//! # Usage contract
//!
//! Every usage mapper in this module emits OpenAI subset semantics:
//! `reasoning_tokens` (when known) counts a SUBSET of `output_tokens`, and
//! `cached_input_tokens` a subset of `input_tokens`. Settlement prices the
//! reasoning subset at the reasoning rate and the remainder of `output_tokens`
//! at the output rate, so a wire that reports reasoning OUTSIDE its output
//! total would bill every reasoning token at zero unless the mapper folds it
//! back in. Per wire:
//!
//! - OpenAI-shaped wires (Responses via `openai_usage`, Chat Completions via
//!   `openai_compatible_usage`): OpenAI, OpenRouter, DeepSeek, and Fireworks
//!   report reasoning inside the output total; xAI (native and relayed by
//!   Azure Foundry) reports it outside on both wires; Azure Foundry DeepSeek
//!   puts the Chat count in top-level `reasoning_tokens`. The provider's own
//!   `total_tokens` decides: `input + output` is the subset shape and is
//!   forwarded as reported, `input + output + reasoning` is the additive shape
//!   and folds (`fold_openai_shaped_reasoning`). Without a decisive total, a
//!   reasoning count above the output total is impossible under subset
//!   semantics and folds.
//! - Gemini (`gemini_usage`): `thoughtsTokenCount` is additive by Google's
//!   definition (`totalTokenCount` = prompt + candidates + thoughts), so it is
//!   folded into `output_tokens` unconditionally.
//! - Anthropic Messages and Bedrock Converse: thinking is billed inside the
//!   provider's `output_tokens` and no separate count is published, so
//!   `reasoning_tokens` stays `None` and the total is forwarded as reported.
//!
//! A fold whose total leaves the persistable ledger range is a provider
//! contract violation and fails the stream; totals are never clamped.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::errors::Failure;

pub use crate::logprobs::{ChoiceLogprobs, ChoiceLogprobsDelta};

/// Media units one attempt consumed or produced (mirrors python `BilledUnits`;
/// `quantity_milli` is thousandths of a unit, `variant` the priced SKU).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BilledUnits {
    pub kind: String,
    #[serde(default)]
    pub variant: String,
    pub quantity_milli: u64,
    /// Thousandths of a consumed unit billed at the card's input rate (an
    /// xAI image edit's source images); absent when the attempt bills none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_quantity_milli: Option<u64>,
}

/// Normalized token usage mirroring `GatewayUsage` semantics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cached_input_tokens: Option<u64>,
    /// Cache-write tokens inside the input total, present only when the
    /// provider reported a nonzero count. Cache reads and writes are
    /// disjoint subsets of input and have separately configured prices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u64>,
    /// Observed one-hour subset; absent when no complete TTL breakdown exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_1h_input_tokens: Option<u64>,
    /// OpenAI's 12-hour subset of the writes (`ttl_12h_tokens`), disjoint from
    /// the one-hour subset. Settlement prices it at the lane's 12-hour write
    /// rate, 2.5 times input when the card authors none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_12h_input_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    /// Image-modality subset of `output_tokens` (generated images, never
    /// thinking), present only when the provider reported a nonzero count.
    /// Settlement prices it at the lane's image-output rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_output_tokens: Option<u64>,
    /// Image-modality subset of `input_tokens` (an image edit's source
    /// images: OpenAI Images' `input_tokens_details.image_tokens`), present
    /// whenever the provider reported an input breakdown; a reported 0 stays
    /// 0. Settlement prices it at the lane's image-input rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_input_tokens: Option<u64>,
    /// Media units priced by the deployment's unit card; absent on token-priced attempts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub billed_units: Option<BilledUnits>,
    /// What the provider itself reported charging for this attempt, in whole
    /// nano-USD rounded up: OpenRouter's `usage.cost` on a non-BYOK answer
    /// (`usage/provider_cost.rs`). Absent on every other provider and answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_reported_cost_nano_usd: Option<u64>,
    /// Web searches the PROVIDER ran inside this attempt and bills per call
    /// (OpenAI Responses `web_search_call` items whose action is a search;
    /// `open_page` and `find_in_page` are not billed), present only when
    /// nonzero. Settlement prices them at the lane's per-call web search
    /// rate; the gateway's own searches are `web_search_requests` instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_web_search_calls: Option<u64>,
    /// The provider read this call's cache writes back in-call (Google explicit
    /// caching). Settlement stays disjoint; Chat reports the writes inside
    /// `cached_tokens` too, as OpenRouter's Gemini relay does. A rendering fact
    /// only, never serialized.
    #[serde(skip)]
    pub cache_writes_read_back: bool,
}

/// One completed tool call with provider-order raw argument text.
#[derive(Debug, Clone)]
pub struct CompletedToolCall {
    pub call_id: String,
    pub name: String,
    /// Nested tool tree (Responses `namespace`) that declared this call,
    /// preserved verbatim through retention and the client stream because
    /// the provider rejects a namespaced call replayed without it.
    pub namespace: Option<String>,
    /// Opaque SDK 3.0 `caller` attribution (for example
    /// `{"type": "program", "id": ...}`) naming the program that invoked
    /// this call; carried verbatim like `namespace` so the item
    /// round-trips exactly as the provider emitted it.
    pub caller: Option<Value>,
    /// Gemini's opaque `thoughtSignature` on this `functionCall` part. The
    /// next request must echo it with the call, so it reaches the caller
    /// (Chat and Responses `extra_content.google.thought_signature`) and
    /// returns on the replayed call.
    pub thought_signature: Option<String>,
    pub provider_item_id: Option<String>,
    pub provider_status: Option<ProviderOutputItemStatus>,
    /// Raw provider-order argument text: a validated JSON object for
    /// function calls, freeform text for custom (freeform) tool calls.
    pub raw_arguments: String,
    /// Whether this is a freeform custom tool call (Responses-only).
    pub custom: bool,
}

/// Provider-owned Responses output-item kind whose identity must remain exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderOutputItemKind {
    Reasoning,
    FunctionCall,
    CustomToolCall,
    Message,
}

/// Provider-owned Responses item lifecycle status preserved byte-for-byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderOutputItemStatus {
    InProgress,
    Completed,
    Incomplete,
}

impl ProviderOutputItemStatus {
    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "in_progress" => Some(Self::InProgress),
            "completed" => Some(Self::Completed),
            "incomplete" => Some(Self::Incomplete),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
        }
    }
}

/// Optional phase attached to an OpenAI Responses assistant message item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderAssistantMessagePhase {
    Commentary,
    FinalAnswer,
}

impl ProviderAssistantMessagePhase {
    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "commentary" => Some(Self::Commentary),
            "final_answer" => Some(Self::FinalAnswer),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Commentary => "commentary",
            Self::FinalAnswer => "final_answer",
        }
    }
}

/// One ordered provider-neutral stream event.
#[derive(Debug, Clone)]
pub enum Event {
    /// Capture-only Gemini part. Thought text is a summary; signatures are opaque.
    GeminiThoughtPart(std::sync::Arc<Value>),
    TextDelta(String),
    /// One complete generated image, encoded as a validated inline data URL.
    Image(String),
    RefusalDelta(String),
    /// Ordered probability metadata for one Chat choice. This is independent
    /// of text because providers may send a metadata-only chunk.
    ChoiceLogprobsDelta(ChoiceLogprobsDelta),
    /// One text delta for a specific provider-owned assistant message item.
    ProviderTextDelta {
        output_index: u32,
        item_id: String,
        delta: String,
    },
    /// One native Responses output-text probability observation. The raw
    /// provider record is retained by phase; terminal reconciliation owns any
    /// structural comparison and never synthesizes token bytes.
    ProviderResponsesLogprobs {
        output_index: u32,
        item_id: String,
        content_index: u32,
        phase: String,
        records: Value,
    },
    /// One refusal delta for a specific provider-owned assistant message item.
    ProviderRefusalDelta {
        output_index: u32,
        item_id: String,
        delta: String,
    },
    /// Reserve a public Responses slot at the provider's item-start boundary.
    ProviderOutputItemStarted {
        output_index: u32,
        item_id: Option<String>,
        kind: ProviderOutputItemKind,
        status: Option<ProviderOutputItemStatus>,
        phase: Option<ProviderAssistantMessagePhase>,
    },
    /// Close one provider-owned output item with its exact lifecycle metadata.
    ProviderOutputItemCompleted {
        output_index: u32,
        item_id: Option<String>,
        kind: ProviderOutputItemKind,
        status: Option<ProviderOutputItemStatus>,
        phase: Option<ProviderAssistantMessagePhase>,
    },
    ReasoningSummaryDelta {
        output_index: u32,
        summary_index: u32,
        item_id: String,
        delta: String,
    },
    /// Verbatim Anthropic extended-thinking text for one provider block.
    ThinkingDelta {
        index: u32,
        delta: String,
    },
    /// Opaque cryptographic signature closing one Anthropic thinking block;
    /// it must round-trip byte-exact or the provider rejects the replay.
    ThinkingSignature {
        index: u32,
        signature: String,
    },
    /// One complete opaque Anthropic redacted-thinking block.
    RedactedThinking {
        index: u32,
        data: String,
    },
    /// One opaque OpenAI Responses encrypted reasoning payload, keyed by its
    /// provider output-item index.
    EncryptedReasoning {
        output_index: u32,
        item_id: String,
        encrypted_content: String,
    },
    /// Plaintext reasoning from an OpenAI-compatible origin that has no
    /// reasoning replay route (`reasoning_content` / `reasoning` deltas). It is
    /// display copy only: it never seals a carrier and is never replayed, and
    /// each encoder renders it only on a rung whose reasoning display is on.
    ReasoningTextDelta(String),
    /// Opaque Fireworks Chat reasoning, bound to the exact issuing route.
    ReasoningContentDelta {
        route_sha256: String,
        delta: String,
    },
    ToolCallStarted {
        /// Whether the public call carries freeform custom input.
        custom: bool,
        index: u32,
        call_id: String,
        name: String,
        /// Nested tool tree (Responses `namespace`) that declared this call;
        /// present only on native Responses streams and preserved verbatim
        /// because the provider rejects a namespaced call replayed without it.
        namespace: Option<String>,
        /// Opaque SDK 3.0 `caller` attribution carried verbatim like
        /// `namespace`.
        caller: Option<Value>,
        /// Gemini's opaque `thoughtSignature` for this call, known when the
        /// call opens (Gemini delivers each call whole with its signature).
        thought_signature: Option<String>,
    },
    ToolArgumentsDelta {
        index: u32,
        delta: String,
    },
    ToolCallCompleted {
        index: u32,
        call: CompletedToolCall,
    },
    /// One provider-executed Anthropic server tool invocation opening
    /// (`server_tool_use`); the provider runs the tool itself, so these
    /// never become client tool calls or affect the tool-use stop reason.
    ServerToolUseStarted {
        index: u32,
        call_id: String,
        name: String,
    },
    /// Raw provider-order input fragment for one open server tool use.
    ServerToolArgumentsDelta {
        index: u32,
        delta: String,
    },
    /// One completed server tool invocation with its validated input text.
    ServerToolUseCompleted {
        index: u32,
        call: CompletedToolCall,
    },
    /// One whole verbatim Anthropic server-tool result content block
    /// (`web_search_tool_result`), carried as compact JSON text: the result
    /// arrives complete in its start frame and must reach the caller intact.
    ServerToolResult {
        index: u32,
        block: String,
    },
    /// One OpenAI Responses hosted-tool output item opening
    /// (`web_search_call`, `mcp_call`, `code_interpreter_call`, ...). The
    /// provider executes the tool itself and owns the item's shape, so the
    /// whole item is carried verbatim as compact JSON: the caller (and its
    /// next-turn echo) must see exactly what the provider produced.
    HostedToolItemStarted {
        output_index: u32,
        item_id: String,
        item_type: String,
        item: String,
    },
    /// One verbatim per-type lifecycle or delta frame for an open hosted
    /// tool item (`response.web_search_call.searching`,
    /// `response.mcp_call_arguments.delta`, ...), carried as compact JSON.
    /// The Responses encoder re-stamps only the public output index and
    /// sequence number; every other payload field passes through untouched.
    HostedToolItemProgress {
        output_index: u32,
        item_id: String,
        event_type: String,
        payload: String,
    },
    /// One completed hosted tool item with its final verbatim JSON, from the
    /// provider's `response.output_item.done` (or the last-seen item when the
    /// terminal response arrived first).
    HostedToolItemCompleted {
        output_index: u32,
        item_id: String,
        item_type: String,
        item: String,
    },
    /// One whole verbatim OpenAI Responses output-text annotation
    /// (`response.output_text.annotation.added`: URL citations from hosted
    /// web search), carried as compact JSON and attached to the open
    /// provider-owned assistant message item.
    ProviderTextAnnotation {
        output_index: u32,
        item_id: String,
        annotation: String,
    },
    /// Provider text content-block boundary on the Anthropic wire. Emitted
    /// before that block's first text delta so the Messages encoder can
    /// mirror the provider's block structure (citations attach per block);
    /// encoders without a block concept ignore it.
    TextBlockStarted {
        index: u32,
    },
    /// One whole verbatim citation object attached to the open Anthropic
    /// text block (`citations_delta`), carried as compact JSON text.
    CitationDelta {
        index: u32,
        citation: String,
    },
    /// Anthropic `message_delta.delta.safeguard_results`: the provider's
    /// verdicts for the caller's `safeguards` request field, opaque JSON
    /// re-emitted unchanged only on the Messages surface.
    SafeguardResults(Value),
    Usage(Usage),
    Completed,
    Incomplete,
    /// The gateway cut the stream at one of the caller's stop sequences on a
    /// wire that has no stop field (OpenAI Responses). Settles as completed;
    /// the Messages encoder reports `stop_sequence` with this exact value.
    StoppedAtSequence(String),
    /// Anthropic `pause_turn` terminal: the provider paused a long-running
    /// server-tool turn and expects the caller to resend the conversation to
    /// continue it. Settlement treats it like a completed turn; the Messages
    /// encoder must preserve the stop reason or the caller never resumes.
    PausedTurn,
    Failed(Failure),
}

impl Event {
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Event::Completed
                | Event::Incomplete
                | Event::StoppedAtSequence(_)
                | Event::PausedTurn
                | Event::Failed(_)
        )
    }

    /// Whether this event advances generation rather than keeping transport
    /// alive. Private reasoning is progress even when its text stays hidden.
    /// Item-open scaffolding, empty deltas and usage alone do not renew idle.
    pub fn is_generation_progress(&self) -> bool {
        if self.is_output_token() {
            return true;
        }
        match self {
            Event::GeminiThoughtPart(part) => {
                part.get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty())
                    || part
                        .get("thoughtSignature")
                        .and_then(Value::as_str)
                        .is_some_and(|text| !text.is_empty())
            }
            Event::ThinkingSignature { signature, .. } => !signature.is_empty(),
            Event::RedactedThinking { data, .. } => !data.is_empty(),
            Event::EncryptedReasoning {
                encrypted_content, ..
            } => !encrypted_content.is_empty(),
            Event::ToolCallCompleted { .. }
            | Event::ServerToolUseCompleted { .. }
            | Event::ServerToolResult { .. }
            | Event::HostedToolItemProgress { .. }
            | Event::HostedToolItemCompleted { .. }
            | Event::CitationDelta { .. }
            | Event::ProviderTextAnnotation { .. } => true,
            _ => false,
        }
    }

    /// Whether this event starts visible output for time-to-first-token accounting.
    /// Empty text, refusal, reasoning, and tool-argument deltas do not count.
    /// A tool-call or hosted-tool start counts even before arguments arrive.
    /// Structural `ProviderOutputItemStarted` frames only reserve slots and do not
    /// count. Neither do opaque reasoning carriers (`ThinkingSignature`,
    /// `RedactedThinking`, `EncryptedReasoning`), usage, closes, or terminal frames.
    pub fn is_output_token(&self) -> bool {
        match self {
            Event::TextDelta(text)
            | Event::RefusalDelta(text)
            | Event::Image(text)
            | Event::ReasoningTextDelta(text) => !text.is_empty(),
            Event::ProviderTextDelta { delta, .. }
            | Event::ProviderRefusalDelta { delta, .. }
            | Event::ReasoningSummaryDelta { delta, .. }
            | Event::ThinkingDelta { delta, .. }
            | Event::ReasoningContentDelta { delta, .. }
            | Event::ToolArgumentsDelta { delta, .. }
            | Event::ServerToolArgumentsDelta { delta, .. } => !delta.is_empty(),
            Event::ToolCallStarted { .. }
            | Event::ServerToolUseStarted { .. }
            // A hosted tool item start is the provider beginning visible
            // work, the same first-token signal as a tool-call start.
            | Event::HostedToolItemStarted { .. } => true,
            _ => false,
        }
    }
}

/// Render one event as the content-bearing JSON object used by dialect parity
/// fixtures: the same field vocabulary the fixture-event parser accepts, plus
/// the failure class and safe message for terminal failures.
pub fn simplified_event(event: &Event) -> Value {
    match event {
        Event::GeminiThoughtPart(part) => {
            serde_json::json!({"kind": "gemini_thought_part", "part": part})
        }
        Event::Image(url) => serde_json::json!({"kind": "image", "url": url}),
        Event::TextDelta(text) => serde_json::json!({"kind": "text_delta", "text": text}),
        Event::RefusalDelta(text) => serde_json::json!({"kind": "refusal_delta", "text": text}),
        Event::ChoiceLogprobsDelta(delta) => {
            serde_json::json!({"kind": "choice_logprobs_delta", "choice_index": delta.choice_index, "logprobs": delta.logprobs})
        }
        Event::ProviderTextDelta {
            output_index,
            item_id,
            delta,
        } => serde_json::json!({
            "kind": "provider_text_delta",
            "output_index": output_index,
            "item_id": item_id,
            "text": delta,
        }),
        Event::ProviderResponsesLogprobs {
            output_index,
            item_id,
            content_index,
            phase,
            records,
        } => serde_json::json!({
            "kind": "provider_responses_logprobs",
            "output_index": output_index,
            "item_id": item_id,
            "content_index": content_index,
            "phase": phase,
            "records": records,
        }),
        Event::ProviderRefusalDelta {
            output_index,
            item_id,
            delta,
        } => serde_json::json!({
            "kind": "provider_refusal_delta",
            "output_index": output_index,
            "item_id": item_id,
            "text": delta,
        }),
        Event::ProviderOutputItemStarted {
            output_index,
            item_id,
            kind,
            status,
            phase,
        } => {
            let mut payload = serde_json::json!({
                "kind": "provider_output_item_started",
                "output_index": output_index,
                "item_type": match kind {
                    ProviderOutputItemKind::Reasoning => "reasoning",
                    ProviderOutputItemKind::FunctionCall => "function_call",
                    ProviderOutputItemKind::CustomToolCall => "custom_tool_call",
                    ProviderOutputItemKind::Message => "message",
                },
            });
            add_provider_item_metadata(&mut payload, item_id, *status, *phase);
            payload
        }
        Event::ProviderOutputItemCompleted {
            output_index,
            item_id,
            kind,
            status,
            phase,
        } => {
            let mut payload = serde_json::json!({
                "kind": "provider_output_item_completed",
                "output_index": output_index,
                "item_type": match kind {
                ProviderOutputItemKind::Reasoning => "reasoning",
                ProviderOutputItemKind::FunctionCall => "function_call",
                ProviderOutputItemKind::CustomToolCall => "custom_tool_call",
                ProviderOutputItemKind::Message => "message",
                },
            });
            add_provider_item_metadata(&mut payload, item_id, *status, *phase);
            payload
        }
        Event::ReasoningSummaryDelta {
            output_index,
            summary_index,
            item_id,
            delta,
        } => serde_json::json!({
            "kind": "reasoning_summary_delta",
            "output_index": output_index,
            "summary_index": summary_index,
            "item_id": item_id,
            "text": delta,
        }),
        Event::ThinkingDelta { index, delta } => serde_json::json!({
            "kind": "thinking_delta",
            "index": index,
            "text": delta,
        }),
        Event::ThinkingSignature { index, signature } => serde_json::json!({
            "kind": "thinking_signature",
            "index": index,
            "signature": signature,
        }),
        Event::RedactedThinking { index, data } => serde_json::json!({
            "kind": "redacted_thinking",
            "index": index,
            "data": data,
        }),
        Event::EncryptedReasoning {
            output_index,
            item_id,
            encrypted_content,
        } => serde_json::json!({
            "kind": "encrypted_reasoning",
            "output_index": output_index,
            "item_id": item_id,
            "encrypted_content": encrypted_content,
        }),
        Event::ReasoningTextDelta(text) => {
            serde_json::json!({"kind": "reasoning_text_delta", "text": text})
        }
        Event::ReasoningContentDelta {
            route_sha256,
            delta,
        } => serde_json::json!({
            "kind": "reasoning_content_delta",
            "route_sha256": route_sha256,
            "text": delta,
        }),
        Event::ToolCallStarted {
            custom,
            index,
            call_id,
            name,
            namespace,
            caller,
            thought_signature,
        } => {
            let mut payload = serde_json::json!({
                "kind": "tool_call_started",
                "index": index,
                "call_id": call_id,
                "name": name,
            });
            if *custom {
                payload["custom"] = Value::Bool(true);
            }
            if let Some(namespace) = namespace {
                payload["namespace"] = Value::String(namespace.clone());
            }
            if let Some(caller) = caller {
                payload["caller"] = caller.clone();
            }
            if let Some(signature) = thought_signature {
                payload["thought_signature"] = Value::String(signature.clone());
            }
            payload
        }
        Event::ToolArgumentsDelta { index, delta } => serde_json::json!({
            "kind": "tool_arguments_delta",
            "index": index,
            "text": delta,
        }),
        Event::ToolCallCompleted { index, call } => {
            let mut payload = serde_json::json!({
                "kind": "tool_call_completed",
                "index": index,
                "call_id": call.call_id,
                "name": call.name,
                "raw_arguments": call.raw_arguments,
            });
            if let Some(namespace) = &call.namespace {
                payload["namespace"] = Value::String(namespace.clone());
            }
            if let Some(caller) = &call.caller {
                payload["caller"] = caller.clone();
            }
            if let Some(signature) = &call.thought_signature {
                payload["thought_signature"] = Value::String(signature.clone());
            }
            if let Some(item_id) = &call.provider_item_id {
                payload["item_id"] = Value::String(item_id.clone());
            }
            if let Some(status) = call.provider_status {
                payload["status"] = Value::String(status.as_str().to_string());
            }
            payload
        }
        Event::ServerToolUseStarted {
            index,
            call_id,
            name,
        } => serde_json::json!({
            "kind": "server_tool_use_started",
            "index": index,
            "call_id": call_id,
            "name": name,
        }),
        Event::ServerToolArgumentsDelta { index, delta } => serde_json::json!({
            "kind": "server_tool_arguments_delta",
            "index": index,
            "text": delta,
        }),
        Event::ServerToolUseCompleted { index, call } => serde_json::json!({
            "kind": "server_tool_use_completed",
            "index": index,
            "call_id": call.call_id,
            "name": call.name,
            "raw_arguments": call.raw_arguments,
        }),
        Event::ServerToolResult { index, block } => serde_json::json!({
            "kind": "server_tool_result",
            "index": index,
            "block": block,
        }),
        Event::HostedToolItemStarted {
            output_index,
            item_id,
            item_type,
            item,
        } => serde_json::json!({
            "kind": "hosted_tool_item_started",
            "output_index": output_index,
            "item_id": item_id,
            "item_type": item_type,
            "item": item,
        }),
        Event::HostedToolItemProgress {
            output_index,
            item_id,
            event_type,
            payload,
        } => serde_json::json!({
            "kind": "hosted_tool_item_progress",
            "output_index": output_index,
            "item_id": item_id,
            "event_type": event_type,
            "payload": payload,
        }),
        Event::HostedToolItemCompleted {
            output_index,
            item_id,
            item_type,
            item,
        } => serde_json::json!({
            "kind": "hosted_tool_item_completed",
            "output_index": output_index,
            "item_id": item_id,
            "item_type": item_type,
            "item": item,
        }),
        Event::ProviderTextAnnotation {
            output_index,
            item_id,
            annotation,
        } => serde_json::json!({
            "kind": "provider_text_annotation",
            "output_index": output_index,
            "item_id": item_id,
            "annotation": annotation,
        }),
        Event::TextBlockStarted { index } => serde_json::json!({
            "kind": "text_block_started",
            "index": index,
        }),
        Event::CitationDelta { index, citation } => serde_json::json!({
            "kind": "citation_delta",
            "index": index,
            "citation": citation,
        }),
        Event::SafeguardResults(results) => {
            serde_json::json!({"kind": "safeguard_results", "results": results})
        }
        Event::Usage(usage) => {
            let mut payload = serde_json::json!({
                "kind": "usage",
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cached_input_tokens": usage.cached_input_tokens,
                "reasoning_tokens": usage.reasoning_tokens,
            });
            if let Some(creation) = usage.cache_creation_input_tokens {
                payload["cache_creation_input_tokens"] = serde_json::json!(creation);
            }
            if let Some(hour) = usage.cache_creation_1h_input_tokens {
                payload["cache_creation_1h_input_tokens"] = serde_json::json!(hour);
            }
            if let Some(half_day) = usage.cache_creation_12h_input_tokens {
                payload["cache_creation_12h_input_tokens"] = serde_json::json!(half_day);
            }
            if let Some(image) = usage.image_output_tokens {
                payload["image_output_tokens"] = serde_json::json!(image);
            }
            if let Some(image) = usage.image_input_tokens {
                payload["image_input_tokens"] = serde_json::json!(image);
            }
            if let Some(cost) = usage.provider_reported_cost_nano_usd {
                payload["provider_reported_cost_nano_usd"] = serde_json::json!(cost);
            }
            payload
        }
        // A stop-sequence cut is a completed turn to every python consumer
        // (guardrails, retention); only the public encoders name the sequence.
        Event::Completed | Event::StoppedAtSequence(_) => serde_json::json!({"kind": "completed"}),
        Event::Incomplete => serde_json::json!({"kind": "incomplete"}),
        Event::PausedTurn => serde_json::json!({"kind": "paused_turn"}),
        Event::Failed(failure) => {
            let mut value = serde_json::json!({
                "kind": "failed",
                "failure_class": failure.failure_class.as_str(),
                "safe_message": failure.safe_message,
            });
            if let Some(reason) = failure.refusal_reason {
                value["refusal_reason"] = serde_json::json!(reason.as_str());
            }
            value
        }
    }
}

mod item_metadata;
use item_metadata::add_provider_item_metadata;
pub use item_metadata::hosted_item_type_is_invocation;

/// Incremental scan of one JSON-argument accumulation that knows the byte at
/// which the top-level value closed.
///
/// A tool call's arguments are one JSON object, so nothing a provider streams
/// after the byte that closes it can be argument content: it is either an
/// extra delta the shim never should have sent or noise. The scan is a
/// constant-time-per-byte bracket/string tracker (never a re-parse of the
/// whole accumulation), exact for any well-formed prefix; a malformed prefix
/// simply never closes and keeps the strict parse at completion.
#[derive(Debug, Clone, Default)]
pub struct JsonValueScan {
    depth: u32,
    in_string: bool,
    escaped: bool,
    /// Whether the top-level value has closed (depth returned to zero after
    /// a container opened).
    pub closed: bool,
}

impl JsonValueScan {
    /// Feed one fragment; returns the byte offset within it at which the
    /// top-level value closed (exclusive, i.e. the first byte of the tail),
    /// or `None` when the fragment left the value open. Only ASCII
    /// structural bytes advance the scan, so the offset is always a char
    /// boundary.
    pub fn feed(&mut self, fragment: &str) -> Option<usize> {
        if self.closed {
            return Some(0);
        }
        for (offset, byte) in fragment.bytes().enumerate() {
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
                continue;
            }
            match byte {
                b'"' => self.in_string = true,
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' if self.depth > 0 => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        self.closed = true;
                        return Some(offset + 1);
                    }
                }
                _ => {}
            }
        }
        None
    }
}

/// Accumulated per-stream state for one incrementally emitted function call.
#[derive(Debug, Clone)]
pub struct ToolAccumulator {
    pub call_id: String,
    pub name: String,
    /// Nested tool tree (Responses `namespace`) that declared this call.
    pub namespace: Option<String>,
    /// Opaque SDK 3.0 `caller` attribution carried verbatim.
    pub caller: Option<Value>,
    /// Gemini's opaque `thoughtSignature` for this call.
    pub thought_signature: Option<String>,
    pub provider_item_id: Option<String>,
    pub provider_status: Option<ProviderOutputItemStatus>,
    pub raw_arguments: String,
    pub completed: bool,
    pub custom: bool,
    /// Whether this is a provider-executed Anthropic server tool
    /// (`server_tool_use`), whose lifecycle events stay on the dedicated
    /// server-tool variants and never count toward the tool-use stop reason.
    pub server: bool,
    /// Scan of `raw_arguments` for dialects that accumulate through
    /// [`ToolAccumulator::push_arguments`]; dialects that append directly
    /// leave it untouched and never withhold anything.
    scan: JsonValueScan,
    /// Bytes streamed after the argument object closed, never emitted to the
    /// caller; reconciled by [`ToolAccumulator::complete`].
    pub withheld_tail: String,
    /// Whether the call's start (its name) has been emitted to the caller. A
    /// relay may open a tool entry with an empty name and supply it later;
    /// until then the entry accumulates silently and, if it never earns a
    /// name or an argument, is dropped as a phantom instead of failing.
    pub started: bool,
    /// Whether the call id was minted by the gateway because the provider
    /// streamed a null or empty one; a later restated id is then ignored.
    pub id_synthesized: bool,
}

/// Opaque tool IDs share the Python model bound, including signature carriers.
const MAXIMUM_TOOL_CALL_ID_CHARACTERS: usize = 65_536;

impl ToolAccumulator {
    pub fn new(call_id: String, name: String) -> Self {
        Self {
            call_id,
            name,
            namespace: None,
            caller: None,
            thought_signature: None,
            provider_item_id: None,
            provider_status: None,
            raw_arguments: String::new(),
            completed: false,
            custom: false,
            server: false,
            scan: JsonValueScan::default(),
            withheld_tail: String::new(),
            started: true,
            id_synthesized: false,
        }
    }

    pub fn complete(&self) -> Result<CompletedToolCall, String> {
        if !self.custom {
            if !self.withheld_tail.is_empty() {
                // A provider streamed bytes after its argument object closed.
                // Only a content-free tail is dropped (its shape reaches the
                // operator log; never its bytes); anything else is validated
                // as the concatenation the provider actually sent, so the
                // failure names the same parse position it always did.
                match redundant_tail(&self.raw_arguments, &self.withheld_tail) {
                    Some(RedundantTail::Whitespace) => {}
                    Some(shape) => {
                        let line = serde_json::json!({
                            "event": "tool_arguments_tail_dropped",
                            "name": self.name,
                            "shape": shape.as_str(),
                            "tail_bytes": self.withheld_tail.len(),
                        });
                        eprintln!("exp-gateway-native: {line}");
                    }
                    None => {
                        let mut streamed = self.raw_arguments.clone();
                        streamed.push_str(&self.withheld_tail);
                        require_json_object_text(&streamed)?;
                    }
                }
            }
            // Custom (freeform) tool input is opaque text by contract; only
            // function arguments must parse as one JSON object.
            require_json_object_text(&self.raw_arguments)?;
        }
        // Mirror the python ToolCall model constraints so both engines accept
        // exactly the same provider tool-call streams (a call the python
        // engine rejects must not become client-visible history here).
        if self.call_id.is_empty()
            || self.call_id.chars().count() > MAXIMUM_TOOL_CALL_ID_CHARACTERS
            || self.name.is_empty()
            || self.name.chars().count() > 256
            || self
                .namespace
                .as_ref()
                .is_some_and(|namespace| namespace.is_empty() || namespace.chars().count() > 256)
            || self.raw_arguments.chars().count() > 4_000_000
        {
            return Err("streamed tool call is incomplete".to_string());
        }
        Ok(CompletedToolCall {
            call_id: self.call_id.clone(),
            name: self.name.clone(),
            namespace: self.namespace.clone(),
            caller: self.caller.clone(),
            thought_signature: self.thought_signature.clone(),
            provider_item_id: self.provider_item_id.clone(),
            provider_status: self.provider_status,
            raw_arguments: self.raw_arguments.clone(),
            custom: self.custom,
        })
    }
}

mod tool_arguments;
pub use tool_arguments::{redundant_tail, require_json_object_text, RedundantTail};
mod usage;
pub use usage::*;

#[cfg(test)]
mod tests;
