import { readFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { CrewBot, Turn } from "../../shared.js";
import type { CrewRunPlan } from "../crew.js";
import { shorten, words } from "./memory-entries.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * A bot's earlier conversations: its direct chat and the channels it belongs to. Searched through
 * the app's transcript index (`ctx.app.search`) when the app has one, else a bounded scan of the
 * saved history, newest runs first. A bot never reaches another bot's direct chat.
 */

const MAX_CONVERSATIONS = 12;
const MAX_TURNS = 240;
const MAX_TURN_CHARS = 20_000;
const SNIPPET_CHARS = 240;
const READ_MAX_CHARS = 8_000;

export interface SessionTurn { id: string; conversationId: string; chat: string; index: number; at: number; speaker: string; prompt: string; reply: string }
export interface SessionHit { turn: SessionTurn; snippet: string; score: number }

/** The conversations a bot may search: its own chat first, then its channels. */
export function conversationsOf(ctx: CrewFeatureContext, bot: CrewBot): { id: string; chat: string; channel: boolean }[] {
  const channels = ctx.roster().channels.filter((channel) => channel.leadId === bot.id || channel.memberIds.includes(bot.id));
  return [{ id: bot.conversationId, chat: `direct chat with ${bot.name}`, channel: false }, ...channels.map((channel) => ({ id: channel.conversationId, chat: channel.name, channel: true }))];
}

async function speakersOf(ctx: CrewFeatureContext): Promise<Record<string, Record<string, string>>> {
  // The roster keeps which member answered each channel run beside roster.json.
  try { return JSON.parse(await readFile(join(dirname(ctx.dataDir), "speakers.json"), "utf8")) as Record<string, Record<string, string>>; }
  catch { return {}; }
}

/** One saved turn as plain text: the user's message and the bot's reply. */
export function turnText(turn: Turn): { at: number; prompt: string; reply: string } {
  const start = turn.events.find((event) => event.type === "run_start");
  const reply = turn.events.flatMap((event) => (event.type === "text" ? [event.delta] : [])).join("");
  return { at: turn.events[0]?.ts ?? 0, prompt: start?.type === "run_start" ? start.prompt : "", reply: reply.slice(0, MAX_TURN_CHARS) };
}

/** Turns of a bot's conversations, newest first, within the scan bounds. */
export async function recentTurns(ctx: CrewFeatureContext, bot: CrewBot, only?: readonly string[]): Promise<SessionTurn[]> {
  if (!ctx.app.history) return [];
  const speakers = await speakersOf(ctx);
  const conversations = conversationsOf(ctx, bot).filter((entry) => !only || only.includes(entry.id)).slice(0, MAX_CONVERSATIONS);
  const turns: SessionTurn[] = [];
  for (const conversation of conversations) {
    let history: Turn[] = [];
    try { history = await ctx.app.history(conversation.id); } catch { continue; }
    for (const turn of history) {
      const text = turnText(turn);
      const speakerId = conversation.channel ? speakers[conversation.id]?.[turn.id] : bot.id;
      const speaker = ctx.roster().bots.find((entry) => entry.id === speakerId)?.name ?? (conversation.channel ? "a member" : bot.name);
      turns.push({ id: turn.id, conversationId: conversation.id, chat: conversation.chat, index: turn.index, at: text.at, speaker, prompt: text.prompt, reply: text.reply });
    }
  }
  return turns.sort((a, b) => b.at - a.at).slice(0, MAX_TURNS);
}

function snippet(text: string, terms: readonly string[]): string {
  const lower = text.toLowerCase();
  const at = Math.max(0, Math.min(...terms.map((term) => lower.indexOf(term)).filter((index) => index >= 0), text.length) - 80);
  const cut = text.slice(at, at + SNIPPET_CHARS).replace(/\s+/g, " ").trim();
  return `${at > 0 ? "…" : ""}${cut}${at + SNIPPET_CHARS < text.length ? "…" : ""}`;
}

export interface SearchOptions { since?: number; until?: number; limit: number; only?: readonly string[]; exclude?: string }

/** Turns matching a query: every word of a short query, at least half of a longer one. */
export async function searchSessions(ctx: CrewFeatureContext, bot: CrewBot, query: string, options: SearchOptions): Promise<SessionHit[]> {
  const terms = [...new Set(words(query))];
  if (!terms.length) return [];
  const allowed = new Set(conversationsOf(ctx, bot).map((entry) => entry.id).filter((id) => (!options.only || options.only.includes(id)) && id !== options.exclude));
  const inRange = (at: number) => (!options.since || at >= options.since) && (!options.until || at < options.until);
  if (ctx.app.search) {
    const found = (await ctx.app.search(query, { botId: bot.id, limit: options.limit * 3 })).filter((hit) => allowed.has(hit.conversationId));
    const byConversation = new Map<string, SessionTurn[]>();
    const hits: SessionHit[] = [];
    for (const hit of found) {
      if (!byConversation.has(hit.conversationId)) byConversation.set(hit.conversationId, await recentTurns(ctx, bot, [hit.conversationId]));
      const turn = byConversation.get(hit.conversationId)!.find((entry) => entry.index === hit.turnIndex);
      if (turn && inRange(turn.at)) hits.push({ turn, snippet: hit.snippet.replace(/\s+/g, " ").slice(0, SNIPPET_CHARS), score: 1 });
      if (hits.length >= options.limit) break;
    }
    return hits;
  }
  const needed = terms.length <= 2 ? terms.length : Math.ceil(terms.length / 2);
  const hits: SessionHit[] = [];
  for (const turn of await recentTurns(ctx, bot, [...allowed])) {
    if (!inRange(turn.at)) continue;
    const text = `${turn.prompt}\n${turn.reply}`;
    const found = new Set(words(text));
    const score = terms.filter((term) => found.has(term)).length;
    if (score >= needed) hits.push({ turn, snippet: snippet(text, terms), score });
  }
  return hits.sort((a, b) => b.score - a.score || b.turn.at - a.turn.at).slice(0, options.limit);
}

const stamp = new Intl.DateTimeFormat("en-CA", { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false });
export const when = (at: number): string => stamp.format(at).replace(",", "");

export function formatHits(hits: readonly SessionHit[], query: string): string {
  if (!hits.length) return `No earlier conversation matches "${query}".`;
  return hits.map((hit) => `[${when(hit.turn.at)} · ${hit.turn.chat} · ${hit.turn.speaker}] ${hit.snippet}\n  (conversation ${hit.turn.conversationId}, turn ${hit.turn.index})`).join("\n");
}

/** One turn of a conversation the bot belongs to; another bot's chat reads as missing. */
export async function readSession(ctx: CrewFeatureContext, bot: CrewBot, conversationId: string, index: number): Promise<string> {
  if (!conversationsOf(ctx, bot).some((entry) => entry.id === conversationId)) return "No such conversation.";
  const turn = (await recentTurns(ctx, bot, [conversationId])).find((entry) => entry.index === index);
  if (!turn) return "No such turn in that conversation.";
  const text = `[${when(turn.at)} · ${turn.chat}]\nUser: ${turn.prompt}\n${turn.speaker}: ${turn.reply}`;
  return text.length > READ_MAX_CHARS ? `${text.slice(0, READ_MAX_CHARS)}\n[cut at ${READ_MAX_CHARS} characters]` : text;
}

/**
 * What the bot said lately in its other conversations: the newest reply per conversation in the
 * last two days, at most 10 lines, and which conversations they came from.
 */
export async function recentWork(ctx: CrewFeatureContext, plan: CrewRunPlan, now = Date.now()): Promise<{ text: string; from: string[] }> {
  const others = conversationsOf(ctx, plan.speaker).filter((entry) => entry.id !== plan.conversationId).map((entry) => entry.id);
  if (!others.length) return { text: "", from: [] };
  const turns = await recentTurns(ctx, plan.speaker, others);
  const seen = new Set<string>();
  const lines: string[] = [];
  for (const turn of turns) {
    if (now - turn.at > 2 * 86_400_000 || seen.has(turn.conversationId) || turn.speaker !== plan.speaker.name || !turn.reply.trim()) continue;
    seen.add(turn.conversationId);
    lines.push(`- ${turn.chat}, ${when(turn.at)}: ${shorten(turn.reply.replace(/\s+/g, " ").trim(), 140)}`);
    if (lines.length >= 10) break;
  }
  return { text: lines.join("\n"), from: [...seen] };
}
