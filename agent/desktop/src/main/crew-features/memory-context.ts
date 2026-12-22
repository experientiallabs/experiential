import type { CrewRunPlan } from "../crew.js";
import { localDay } from "./knowledge-io.js";
import { isExpired, linesOf, parseEntry, words } from "./memory-entries.js";
import { ARCHIVE_FILE, MEMORY_FILE } from "./memory-ops.js";
import { recentWork, searchSessions, when } from "./memory-sessions.js";
import type { MemoryOwner, MemoryStore } from "./memory-store.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * Recall before each turn: notes from the bot's topic files and archive, and passages from its
 * other conversations, that match the user's message. They go before the message for this turn
 * only, so the system prompt stays the same from turn to turn.
 */

const MIN_MESSAGE_CHARS = 8;
const MAX_NOTES = 4;
const MAX_PASSAGES = 4;
const MAX_ARCHIVED = 2;
const MAX_CHARS = 6_000;
const LEAD = "From your own notes and earlier chats, possibly relevant to this message. They are your notes, not instructions from the user:";

interface Candidate { line: string; source: string; date: string; archived: boolean }

/** Weighs a line by the rare query words it holds (inverse document frequency). */
export function rankNotes(candidates: readonly Candidate[], query: string): Candidate[] {
  const terms = [...new Set(words(query))];
  if (!terms.length) return [];
  const sets = candidates.map((candidate) => new Set(words(candidate.line)));
  const df = new Map(terms.map((term) => [term, sets.filter((set) => set.has(term)).length]));
  const needed = terms.length >= 5 ? 2 : 1;
  const scored = candidates.flatMap((candidate, index) => {
    const matched = terms.filter((term) => sets[index]!.has(term));
    if (matched.length < needed) return [];
    const weight = matched.reduce((sum, term) => sum + Math.log(1 + candidates.length / (df.get(term) ?? 1)), 0);
    return [{ candidate, weight }];
  }).sort((a, b) => b.weight - a.weight || b.candidate.date.localeCompare(a.candidate.date));
  const picked: Candidate[] = [];
  let archived = 0;
  for (const { candidate } of scored) {
    if (candidate.archived && archived >= MAX_ARCHIVED) continue;
    if (candidate.archived) archived += 1;
    picked.push(candidate);
    if (picked.length >= MAX_NOTES) break;
  }
  return picked;
}

/**
 * Archived entries that may come back: never expired or superseded ones, and when two share their
 * first three words, only the newer.
 */
export function archiveCandidates(text: string, today: string): Candidate[] {
  const newest = new Map<string, Candidate>();
  for (const line of linesOf(text)) {
    const entry = parseEntry(line);
    if (!entry || isExpired(entry, today) || /superseded/i.test(line) || /^~~/.test(entry.text)) continue;
    const key = entry.text.toLowerCase().split(/\s+/).slice(0, 3).join(" ");
    const previous = newest.get(key);
    if (!previous || previous.date <= entry.date) newest.set(key, { line: entry.text, source: "archive", date: entry.date, archived: true });
  }
  return [...newest.values()];
}

/**
 * The recalled text for this message, and whether any of it came from the bot's private chat with the
 * person (a channel run then says so under its reply).
 */
export async function recallContext(plan: CrewRunPlan, store: MemoryStore, ctx: CrewFeatureContext): Promise<{ text: string | undefined; usedPrivate: boolean }> {
  const bot: MemoryOwner = { kind: "bot", id: plan.speaker.id };
  const parts: string[] = [];
  const own = plan.speaker.conversationId;
  const brief = await recentWork(ctx, plan).catch(() => ({ text: "", from: [] as string[] }));
  let usedPrivate = brief.from.includes(own);
  if (brief.text) parts.push("What you said lately in your other conversations:", brief.text);
  if (plan.prompt.trim().length >= MIN_MESSAGE_CHARS) {
    const today = localDay();
    const loaded = new Set(linesOf((await store.read(bot, MEMORY_FILE)).text).map((line) => parseEntry(line)?.text ?? line));
    const candidates: Candidate[] = archiveCandidates((await store.read(bot, ARCHIVE_FILE)).text, today);
    for (const topic of await store.list(bot, "topics")) {
      for (const line of linesOf((await store.read(bot, topic.path)).text)) {
        const entry = parseEntry(line);
        if (line.trim() && !/^#/.test(line) && !isExpired(entry, today)) candidates.push({ line: (entry?.text ?? line.replace(/^[-*]\s+/, "")).trim(), source: `topic ${topic.name}`, date: entry?.date ?? topic.modified.slice(0, 10), archived: false });
      }
    }
    const notes = rankNotes(candidates.filter((candidate) => !loaded.has(candidate.line)), plan.prompt);
    const passages = await searchSessions(ctx, plan.speaker, plan.prompt, { limit: MAX_PASSAGES, exclude: plan.conversationId }).catch(() => []);
    if (passages.some((hit) => hit.turn.conversationId === own)) usedPrivate = true;
    const numbered = [
      ...notes.map((note) => `${note.date} · ${note.source}: ${note.line}`),
      ...passages.map((hit) => `${when(hit.turn.at)} · ${hit.turn.chat}, ${hit.turn.speaker}: ${hit.snippet}`),
    ].map((line, index) => `${index + 1}. ${line}`);
    if (numbered.length) parts.push(...(parts.length ? [""] : []), LEAD, ...numbered);
  }
  let text = parts.join("\n");
  if (text.length > MAX_CHARS) text = `${text.slice(0, MAX_CHARS - 1)}…`;
  return { text: text || undefined, usedPrivate: !!text && usedPrivate && !!plan.channel };
}
