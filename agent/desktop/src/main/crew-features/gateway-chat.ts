import { expCodeUserAgent } from "../../../../src/user-agent.js";
import type { CrewGateway } from "./types.js";
import { appHelperModel } from "./app-models.js";

/**
 * One background model call through our gateway (memory upkeep, skill learning, extract, decide):
 * a streamed `/v1/chat/completions` read to its end. Never a vendor endpoint, never the key in a
 * message.
 */

/** The fast model background work prefers when the account can call it. */
export const HELPER_MODEL = "experiential-small";
const CALL_TIMEOUT_MS = 120_000;
const MODELS_TIMEOUT_MS = 15_000;

export interface ChatMessage { role: "system" | "user" | "assistant"; content: string }
export interface GatewayChatOptions {
  model: string;
  messages: ChatMessage[];
  maxTokens?: number;
  /** Ask for a JSON object answer (`response_format: json_object`). */
  json?: boolean;
  signal?: AbortSignal;
  fetch?: typeof globalThis.fetch;
}

const redact = (text: string) => text.replace(/\bxpl[a-z]*_[A-Za-z0-9_-]+/g, "[redacted key]");

function headers(gateway: CrewGateway, accept: string): Record<string, string> {
  return { accept, authorization: `Bearer ${gateway.apiKey}`, "content-type": "application/json", "user-agent": expCodeUserAgent() };
}

function signalFor(signal: AbortSignal | undefined, ms: number): AbortSignal {
  const timeout = AbortSignal.timeout(ms);
  return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

/** The ids the key can call, from `GET /v1/models`. */
export async function gatewayModels(gateway: CrewGateway, options: { signal?: AbortSignal; fetch?: typeof globalThis.fetch } = {}): Promise<string[]> {
  const response = await (options.fetch ?? globalThis.fetch)(`${gateway.baseUrl.replace(/\/+$/, "")}/models`, {
    headers: headers(gateway, "application/json"), signal: signalFor(options.signal, MODELS_TIMEOUT_MS),
  });
  if (!response.ok) throw new Error(`The model list could not be read (${response.status}).`);
  const body = (await response.json()) as { data?: { id?: unknown }[] };
  return (body.data ?? []).flatMap((entry) => (typeof entry.id === "string" ? [entry.id] : []));
}

/**
 * The model for background work: `preferred` (the setting, else the fast helper model) when the
 * key can call it, else `fallback` (usually the bot's own model), else the first listed model.
 */
export async function helperModel(gateway: CrewGateway, preferred: string | undefined, fallback: string | undefined, options: { signal?: AbortSignal; fetch?: typeof globalThis.fetch } = {}): Promise<string> {
  const listed = await gatewayModels(gateway, options);
  // The caller's own choice, then the helper model chosen in Settings, then the built-in fast one.
  for (const wanted of [preferred, appHelperModel(), HELPER_MODEL, fallback]) if (wanted && listed.includes(wanted)) return wanted;
  if (!listed[0]) throw new Error("No model is available on your account right now.");
  return listed[0];
}

/** The whole answer of one chat completion, streamed and joined. */
export async function gatewayChat(gateway: CrewGateway | null, options: GatewayChatOptions): Promise<string> {
  if (!gateway) throw new Error("Sign in to use the gateway.");
  const response = await (options.fetch ?? globalThis.fetch)(`${gateway.baseUrl.replace(/\/+$/, "")}/chat/completions`, {
    method: "POST",
    headers: headers(gateway, "text/event-stream"),
    signal: signalFor(options.signal, CALL_TIMEOUT_MS),
    body: JSON.stringify({
      model: options.model, messages: options.messages, stream: true,
      ...(options.maxTokens ? { max_tokens: options.maxTokens } : {}),
      ...(options.json ? { response_format: { type: "json_object" } } : {}),
    }),
  });
  const raw = await response.text();
  if (!response.ok) {
    let message = raw.trim().slice(0, 300);
    try { const body = JSON.parse(raw) as { error?: { message?: string } }; if (body.error?.message) message = body.error.message; } catch { /* not JSON */ }
    throw new Error(`The model refused the request (${response.status}): ${redact(message)}`);
  }
  if (!raw.includes("data:")) {
    // A non-streamed answer.
    const body = JSON.parse(raw) as { choices?: { message?: { content?: string } }[] };
    return body.choices?.[0]?.message?.content ?? "";
  }
  let text = "";
  for (const line of raw.split("\n")) {
    const data = line.startsWith("data:") ? line.slice(5).trim() : "";
    if (!data || data === "[DONE]") continue;
    try {
      const chunk = JSON.parse(data) as { choices?: { delta?: { content?: string } }[] };
      text += chunk.choices?.[0]?.delta?.content ?? "";
    } catch { /* a keepalive or a partial line */ }
  }
  return text;
}

/** The first JSON object in a model's answer (models sometimes wrap it in a code fence), or null. */
export function parseJsonAnswer(text: string): unknown {
  const fenced = /```(?:json)?\s*([\s\S]*?)```/.exec(text)?.[1] ?? text;
  const start = fenced.indexOf("{");
  const end = fenced.lastIndexOf("}");
  if (start < 0 || end <= start) return null;
  try { return JSON.parse(fenced.slice(start, end + 1)); } catch { return null; }
}
