import type { Turn } from "../../shared.js";
import { gatewayChat, helperModel, parseJsonAnswer } from "./gateway-chat.js";
import { redactSecrets } from "./knowledge-io.js";
import { checkDraft, checkName, normalizeName } from "./skills-text.js";
import type { CrewGateway } from "./types.js";

/**
 * Learning skills from conversations: a bounded digest of a finished conversation, a privacy filter,
 * and one helper-model call that may draft a new skill or an improvement. The draft is only ever a
 * proposal; the person reviews it before anything loads. Also: honest use counts from run events
 * and the word matcher that points a turn at the one skill it is about.
 */

export const LEARN_EVERY_MS = 30 * 60_000;
export const LEARN_DAILY_CAP = 12;
export const DEFAULT_REVIEW_STEPS = 10;
const DIGEST_CHARS = 12_000;
const TURNS = 6;

export function checkReviewSteps(value: unknown): number {
  const steps = typeof value === "number" ? value : Number(value);
  if (!Number.isInteger(steps) || steps < 3 || steps > 100) throw new Error("Use between 3 and 100 tool steps.");
  return steps;
}

/** Tool steps (tool calls) of one run. */
export const toolSteps = (turn: Turn | undefined) => turn?.events.filter((event) => event.type === "tool_start").length ?? 0;

const EMAIL = /\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b/g;
const PHONE = /(?<!\w)\+?\d[\d ().-]{7,}\d(?!\w)/g;
const HOME = /(?:\/Users|\/home)\/[^/\s]+/g;

/**
 * What may leave a conversation in a lesson: no keys, emails, phone numbers or home folder names,
 * and none of the given names (the bots, and people who introduced themselves; see `namesIn`).
 */
export function privacyFilter(text: string, names: readonly string[] = []): string {
  let result = redactSecrets(text).replace(EMAIL, "[email]").replace(PHONE, "[number]").replace(HOME, "~");
  for (const name of names) if (name.trim().length > 1) result = result.replace(new RegExp(`\\b${name.trim().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "g"), "the person");
  return result;
}

/** Names people gave in the conversation ("my name is Ada Lovelace", "I'm Bo"). */
export function namesIn(turns: readonly Turn[]): string[] {
  const names = new Set<string>();
  for (const turn of turns) for (const event of turn.events) {
    if (event.type !== "run_start") continue;
    for (const match of event.prompt.matchAll(/\b(?:[Mm]y name is|I am|I'm|[Tt]his is|[Cc]all me)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)/g)) names.add(match[1]!);
  }
  return [...names];
}

function clip(text: string, max: number): string { return text.length > max ? `${text.slice(0, max)}...` : text; }

/** The last turns of a conversation as plain text: the person's messages, each tool call, the bot's answers. */
export function digestOf(turns: readonly Turn[], names: readonly string[]): string {
  const parts: string[] = [];
  for (const turn of turns.slice(-TURNS)) {
    for (const event of turn.events) {
      if (event.type === "run_start") parts.push(`Person: ${clip(event.prompt, 1500)}`);
      if (event.type === "tool_start") parts.push(`Tool ${event.name}: ${clip(JSON.stringify(event.args), 240)}`);
    }
    const text = turn.events.flatMap((event) => event.type === "text" ? [event.delta] : []).join("");
    if (text.trim()) parts.push(`Bot: ${clip(text.trim(), 1500)}`);
  }
  const digest = privacyFilter(parts.join("\n"), names);
  return digest.length > DIGEST_CHARS ? digest.slice(-DIGEST_CHARS) : digest;
}

const SYSTEM = [
  "You review a finished conversation between a person and their AI assistant, and decide whether it shows a reusable procedure worth keeping as a skill: steps that worked, a format the person wants, an order of work, checks to run.",
  "Only propose a skill when the same kind of task will clearly come again. Write it as general instructions, never about this one occasion. Never include names of people, emails, numbers, keys or private details.",
  "If one of the existing skills covers it, improve that one instead (same name, full new instructions).",
  'Answer with one JSON object: {"action":"none"} or {"action":"create"|"improve","name":"lowercase-with-hyphens","description":"one line: what it does and when to use it","instructions":"Markdown with sections When to use, Steps, Checks","reason":"one short sentence"}.',
].join("\n");

export interface LearnedDraft { action: "create" | "update"; name: string; description: string; instructions: string; reason?: string }

/** One helper-model call. Returns null when the conversation holds nothing worth keeping. */
export async function draftFromConversation(gateway: CrewGateway | null, input: {
  botModel: string; existing: { name: string; description: string }[]; digest: string; names: readonly string[]; fetch?: typeof globalThis.fetch; signal?: AbortSignal;
}): Promise<LearnedDraft | null> {
  if (!gateway) throw new Error("Sign in to learn skills.");
  const model = await helperModel(gateway, undefined, input.botModel, { fetch: input.fetch, signal: input.signal });
  const existing = input.existing.length ? input.existing.map((entry) => `- ${entry.name}: ${entry.description}`).join("\n") : "(none)";
  const answer = await gatewayChat(gateway, { model, json: true, maxTokens: 1800, fetch: input.fetch, signal: input.signal, messages: [
    { role: "system", content: SYSTEM },
    { role: "user", content: `Existing skills:\n${existing}\n\nConversation:\n${input.digest}` },
  ] });
  const parsed = parseJsonAnswer(answer) as Record<string, unknown> | null;
  if (!parsed || (parsed.action !== "create" && parsed.action !== "improve")) return null;
  const name = checkName(normalizeName(String(parsed.name ?? "")));
  const draft = checkDraft({ name, description: privacyFilter(String(parsed.description ?? ""), input.names), instructions: privacyFilter(String(parsed.instructions ?? ""), input.names) });
  const improves = parsed.action === "improve" && input.existing.some((entry) => entry.name === name);
  return { action: improves ? "update" : "create", ...draft, ...(typeof parsed.reason === "string" ? { reason: privacyFilter(parsed.reason, input.names).slice(0, 300) } : {}) };
}

/** Skills a run used: a launch (`/skill:name`) and each skill file the bot read. */
export function skillsUsed(turn: Turn | undefined): string[] {
  if (!turn) return [];
  const names = new Set<string>();
  for (const event of turn.events) {
    if (event.type === "run_start") { const launched = /^\/skill:([a-z0-9-]{1,64})/.exec(event.prompt)?.[1]; if (launched) names.add(launched); }
    if (event.type === "tool_start" && event.name === "read" && typeof event.args.path === "string") {
      const path = event.args.path;
      const match = /\/skills\/([a-z0-9-]{1,64})\.md$/.exec(path) ?? /\/([a-z0-9-]{1,64})\/SKILL\.md$/.exec(path);
      if (match) names.add(match[1]!);
    }
  }
  return [...names];
}

const STOP = new Set(["about", "after", "again", "also", "before", "could", "every", "from", "have", "into", "just", "like", "make", "more", "need", "only", "please",
  "should", "some", "than", "that", "their", "them", "then", "there", "these", "they", "this", "those", "want", "what", "when", "where", "which", "while", "with", "would", "your", "skill", "skills", "using", "used"]);
const words = (text: string) => new Set(text.toLowerCase().split(/[^a-z0-9]+/).filter((word) => word.length >= 4 && !STOP.has(word)));

/** The one skill a message is about, by words alone (name words count twice), or null when none clearly is. */
export function topicSkill(prompt: string, skills: readonly { name: string; description: string }[]): string | null {
  const asked = words(prompt);
  if (!asked.size) return null;
  const scored = skills.map((skill) => {
    const name = words(skill.name.replace(/-/g, " "));
    const described = words(skill.description);
    let score = 0;
    for (const word of asked) score += name.has(word) ? 2 : described.has(word) ? 1 : 0;
    return { name: skill.name, score };
  }).sort((a, b) => b.score - a.score);
  const [best, next] = scored;
  return best && best.score >= 2 && (!next || best.score > next.score) ? best.name : null;
}
