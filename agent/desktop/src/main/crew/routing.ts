import type { CrewBot } from "../../shared.js";
import { crewAgentName } from "../../shared.js";
import { ROUTING_BUDGET_MS, ROUTING_THRESHOLD } from "../../crew-rooms.js";
import type { CrewGateway } from "../crew-features/types.js";

/** The router's verdict: a member, everyone, or no confident pick (the caller falls back to the lead). */
export type RouteVerdict =
  | { kind: "member"; botId: string; probability: number }
  | { kind: "everyone"; probability: number }
  | { kind: "fallback"; reason: "low_confidence" | "malformed" | "unknown" | "timeout" | "error"; probability?: number };

export interface RouteRequest {
  gateway: CrewGateway;
  model: string;
  channelName: string;
  members: readonly CrewBot[];
  /** Recent channel lines, oldest first ("Name: text"). */
  recent: readonly string[];
  message: string;
  budgetMs?: number;
  fetch?: typeof fetch;
}

export const EVERYONE_CHOICE = "__everyone__";
const INSTRUCTIONS = [
  "You route one message in a group chat between a user and their bots to the bot that should answer it.",
  "Choose exactly one option id from the list, or \"__everyone__\" when the message asks every bot to answer.",
  "Answer with one JSON object and nothing else: {\"choice\": \"<option id>\", \"probability\": <0 to 1, how sure you are>}.",
].join("\n");

const clip = (value: string, limit: number) => value.length > limit ? `${value.slice(0, limit - 1)}…` : value;

/** The router's request body: fixed instructions, the options and the channel's state. */
export function routeBody(request: Omit<RouteRequest, "gateway" | "fetch" | "budgetMs">): Record<string, unknown> {
  let budget = 6000;
  const recent: string[] = [];
  for (const line of [...request.recent].reverse()) {
    const clipped = clip(line, 500);
    if (clipped.length > budget) break;
    budget -= clipped.length;
    recent.unshift(clipped);
  }
  const options = [
    ...request.members.map((bot) => ({ id: crewAgentName(bot), name: clip(bot.name, 80), role: clip(bot.role, 120), personality: clip(bot.personality, 400) })),
    { id: EVERYONE_CHOICE, name: "Everyone", role: "Every bot answers in turn." },
  ];
  return {
    model: request.model, stream: true, temperature: 0, max_tokens: 80,
    messages: [
      { role: "system", content: INSTRUCTIONS },
      { role: "user", content: JSON.stringify({ channel: clip(request.channelName, 80), options, recent, message: clip(request.message, 8000) }) },
    ],
  };
}

/** Reads the router's answer, streamed or not, into its content text. */
async function content(response: Response): Promise<string> {
  const body = await response.text();
  if (!body.trimStart().startsWith("data:")) {
    const parsed = JSON.parse(body) as { choices?: { message?: { content?: string } }[] };
    return parsed.choices?.[0]?.message?.content ?? "";
  }
  let text = "";
  for (const line of body.split("\n")) {
    const data = line.startsWith("data:") ? line.slice(5).trim() : "";
    if (!data || data === "[DONE]") continue;
    try {
      const chunk = JSON.parse(data) as { choices?: { delta?: { content?: string } }[] };
      text += chunk.choices?.[0]?.delta?.content ?? "";
    } catch { /* A broken chunk leaves the answer malformed, which falls back. */ }
  }
  return text;
}

/** Turns the router's text into a verdict over these members. */
export function verdict(text: string, members: readonly CrewBot[]): RouteVerdict {
  const json = /\{[\s\S]*\}/.exec(text)?.[0];
  let parsed: { choice?: unknown; probability?: unknown };
  try { parsed = JSON.parse(json ?? "") as typeof parsed; } catch { return { kind: "fallback", reason: "malformed" }; }
  const probability = typeof parsed.probability === "number" && Number.isFinite(parsed.probability) ? parsed.probability : NaN;
  if (typeof parsed.choice !== "string" || !(probability >= 0 && probability <= 1)) return { kind: "fallback", reason: "malformed" };
  if (probability < ROUTING_THRESHOLD) return { kind: "fallback", reason: "low_confidence", probability };
  if (parsed.choice === EVERYONE_CHOICE) return { kind: "everyone", probability };
  const choice = parsed.choice.trim().toLowerCase();
  const bot = members.find((entry) => crewAgentName(entry) === choice || entry.id === parsed.choice || entry.name.toLowerCase() === choice);
  return bot ? { kind: "member", botId: bot.id, probability } : { kind: "fallback", reason: "unknown", probability };
}

/** Asks a small gateway model who should answer, within the routing budget (1.5 s by default). */
export async function routeMessage(request: RouteRequest): Promise<RouteVerdict> {
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), request.budgetMs ?? ROUTING_BUDGET_MS);
  try {
    const response = await (request.fetch ?? fetch)(`${request.gateway.baseUrl.replace(/\/+$/, "")}/chat/completions`, {
      method: "POST", signal: abort.signal,
      headers: { "content-type": "application/json", authorization: `Bearer ${request.gateway.apiKey}` },
      body: JSON.stringify(routeBody(request)),
    });
    if (!response.ok) return { kind: "fallback", reason: "error" };
    return verdict(await content(response), request.members);
  } catch {
    return { kind: "fallback", reason: abort.signal.aborted ? "timeout" : "error" };
  } finally { clearTimeout(timer); }
}
