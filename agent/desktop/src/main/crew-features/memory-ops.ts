import { localDay } from "./knowledge-io.js";
import {
  MEMORY_MAX_CHARS, MEMORY_MAX_LINES, cleanText, type MemoryEntry, entriesOf, formatEntry, isDay, isExpired, joinLines, linesOf, loadable, matching, parseEntry, tidy, words,
  type LoadResult,
} from "./memory-entries.js";
import type { ChangeBy, JournalRow, MemoryOwner, MemoryStore } from "./memory-store.js";

/** The edits a bot and the panel share: add, replace, forget and pin entries, tidy up, recall. */

export const MEMORY_FILE = "MEMORY.md";
export const ARCHIVE_FILE = "archive.md";
export const ABOUT_FILE = "ABOUT.md";

export const capacityOf = (text: string, today = localDay()): LoadResult => loadable(text, today, { maxChars: MEMORY_MAX_CHARS, maxLines: MEMORY_MAX_LINES });

export interface AddResult { row: JournalRow | null; line: string; moved: string[] }

/**
 * Adds one dated fact. When MEMORY.md would no longer load whole, the oldest dated entries (never
 * pinned ones or the new one) move to the archive first, so the newest facts always load.
 */
export async function addEntry(store: MemoryStore, owner: MemoryOwner, rel: string, fact: { text: string; until?: string; by?: string; pinned?: boolean; kind?: MemoryEntry["kind"] }, by: ChangeBy): Promise<AddResult> {
  const text = cleanText(fact.text);
  if (!text) throw new Error("Say what to remember.");
  if (fact.until !== undefined && !isDay(fact.until)) throw new Error("until is a date like 2026-12-31.");
  const today = localDay();
  if (fact.until && fact.until < today) throw new Error("That until date has already passed.");
  const line = formatEntry({ date: today, text, ...(fact.until ? { until: fact.until } : {}), ...(fact.kind ? { kind: fact.kind } : {}), ...(fact.by ? { by: fact.by } : {}), ...(fact.pinned ? { pinned: true } : {}) });
  let moved: string[] = [];
  const { row } = await store.update(owner, rel, by, (current) => {
    const lines = linesOf(current ?? "");
    if (lines.some((existing) => parseEntry(existing)?.text.toLowerCase() === text.toLowerCase() && !isExpired(parseEntry(existing), today))) return current;
    lines.push(line);
    if (rel === MEMORY_FILE && owner.kind === "bot") moved = makeRoom(lines, line, today);
    return joinLines(lines);
  });
  if (moved.length) await archive(store, owner, moved, by);
  return { row, line, moved };
}

/** Removes the oldest dated entries from `lines` (in place) until the file loads whole. */
function makeRoom(lines: string[], keep: string, today: string): string[] {
  const moved: string[] = [];
  while (capacityOf(joinLines(lines), today).cutLines > 0) {
    const candidates = lines.map((line, index) => ({ entry: parseEntry(line), index })).filter(({ entry }) => entry && !entry.pinned && entry.line !== keep);
    if (!candidates.length) break;
    candidates.sort((a, b) => a.entry!.date.localeCompare(b.entry!.date) || a.index - b.index);
    moved.push(...lines.splice(candidates[0]!.index, 1));
  }
  return moved;
}

async function archive(store: MemoryStore, owner: MemoryOwner, lines: readonly string[], by: ChangeBy): Promise<void> {
  if (!lines.length || owner.kind === "person") return;
  await store.update(owner, ARCHIVE_FILE, by, (current) => `${current ?? ""}${current && !current.endsWith("\n") ? "\n" : ""}${lines.join("\n")}\n`);
}

/** Lines of a file that a phrase picks out; the exact line wins over partial matches. */
function pick(lines: readonly string[], phrase: string): number[] {
  const exact = lines.flatMap((line, index) => (line === phrase || parseEntry(line)?.text.toLowerCase() === phrase.toLowerCase().trim() ? [index] : []));
  return exact.length ? exact : matching(lines, phrase);
}

/** Replaces the one entry a phrase picks out with a new dated entry. */
export async function replaceEntry(store: MemoryStore, owner: MemoryOwner, rel: string, oldText: string, fact: { text: string; until?: string; by?: string }, by: ChangeBy): Promise<{ row: JournalRow | null; before: string; line: string }> {
  const text = cleanText(fact.text);
  if (!text) throw new Error("Say what the entry should say now.");
  if (fact.until !== undefined && !isDay(fact.until)) throw new Error("until is a date like 2026-12-31.");
  const { row, result } = await store.update<{ before: string; line: string }>(owner, rel, by, (current) => {
    const lines = linesOf(current ?? "");
    const found = pick(lines, oldText);
    if (found.length === 0) throw new Error(`No entry matches "${oldText}". Use memory_recall to find the exact words.`);
    if (found.length > 1) throw new Error(`${found.length} entries match "${oldText}"; quote more of the one to replace.`);
    const old = parseEntry(lines[found[0]!]!);
    const line = formatEntry({ date: localDay(), text, ...(fact.until ? { until: fact.until } : {}), ...(old?.kind ? { kind: old.kind } : {}), ...(fact.by ? { by: fact.by } : {}), ...(old?.pinned ? { pinned: true } : {}) });
    const before = lines[found[0]!]!;
    lines[found[0]!] = line;
    return { text: joinLines(lines), result: { before, line } };
  });
  return { row, ...result! };
}

/** Removes the entries a phrase picks out (at most five at once). */
export async function removeEntries(store: MemoryStore, owner: MemoryOwner, rel: string, phrase: string, by: ChangeBy): Promise<{ row: JournalRow | null; removed: string[] }> {
  if (!phrase.trim()) throw new Error("Say which entry to remove.");
  const { row, result } = await store.update<string[]>(owner, rel, by, (current) => {
    const lines = linesOf(current ?? "");
    const found = pick(lines, phrase);
    if (found.length === 0) throw new Error(`No entry matches "${phrase}". Use memory_recall to find the exact words.`);
    if (found.length > 5) throw new Error(`${found.length} entries match "${phrase}"; quote more of the one to remove.`);
    const removed = found.map((index) => lines[index]!);
    return { text: joinLines(lines.filter((_, index) => !found.includes(index))), result: removed };
  });
  return { row, removed: result ?? [] };
}

/** Removes one exact line (Forget in the panel). */
export async function forgetLine(store: MemoryStore, owner: MemoryOwner, rel: string, line: string, by: ChangeBy): Promise<JournalRow | null> {
  const { row } = await store.update(owner, rel, by, (current) => {
    const lines = linesOf(current ?? "");
    const index = lines.indexOf(line);
    if (index < 0) throw new Error("That note changed or is gone. The list now shows the current notes.");
    lines.splice(index, 1);
    return joinLines(lines);
  });
  return row;
}

/** Rewrites one exact line with a new text (and the same date, until and pin), or pins it. */
export async function editLine(store: MemoryStore, owner: MemoryOwner, rel: string, line: string, change: { text?: string; pinned?: boolean }, by: ChangeBy): Promise<JournalRow | null> {
  return (await editLineTo(store, owner, rel, line, change, by)).row;
}
/** Like `editLine`, also returning the line as it now reads. */
export async function editLineTo(store: MemoryStore, owner: MemoryOwner, rel: string, line: string, change: { text?: string; pinned?: boolean }, by: ChangeBy): Promise<{ row: JournalRow | null; line: string }> {
  let next = line;
  const { row } = await store.update(owner, rel, by, (current) => {
    const lines = linesOf(current ?? "");
    const index = lines.indexOf(line);
    const entry = index < 0 ? null : parseEntry(line);
    if (!entry) throw new Error("That note changed or is gone. The list now shows the current notes.");
    const text = change.text === undefined ? entry.text : cleanText(change.text);
    if (!text) throw new Error("A note needs some text. Use Forget to remove it.");
    const pinned = change.pinned ?? entry.pinned;
    next = formatEntry({ date: change.text === undefined ? entry.date : localDay(), text, ...(entry.until ? { until: entry.until } : {}), ...(entry.kind ? { kind: entry.kind } : {}), ...(entry.by ? { by: entry.by } : {}), ...(pinned ? { pinned: true } : {}) });
    lines[index] = next;
    return joinLines(lines);
  });
  return { row, line: next };
}

export interface TidySummary { at: string; archived: number; merged: number; crossed?: number; filed?: number }

/** Archives expired entries and merges exact duplicates in one memory file. */
export async function tidyFile(store: MemoryStore, owner: MemoryOwner, rel: string, who: string): Promise<{ archived: number; merged: number }> {
  let moved: string[] = [], merged = 0;
  await store.update(owner, rel, { who, source: "tidy" }, (current) => {
    if (current === null) return null;
    const result = tidy(current, localDay());
    moved = result.archived; merged = result.merged;
    return result.kept;
  });
  await archive(store, owner, moved, { who, source: "tidy" });
  return { archived: moved.length, merged };
}

export function tidyText(summary: TidySummary | null): string {
  if (!summary) return "Not tidied yet.";
  const parts = [summary.archived ? `archived ${summary.archived} expired` : "", summary.merged ? `merged ${summary.merged} duplicate${summary.merged === 1 ? "" : "s"}` : "",
    summary.crossed ? `crossed out ${summary.crossed} outdated` : "", summary.filed ? `filed ${summary.filed} into topics` : ""].filter(Boolean);
  return parts.length ? `${parts.join(", ")[0]!.toUpperCase()}${parts.join(", ").slice(1)}.` : "Nothing to tidy.";
}

/** "24h", "3d", "today", "yesterday" or a date, as the first day it covers (YYYY-MM-DD). */
export function dayFrom(value: unknown, now = new Date()): string | undefined {
  if (value === undefined || value === null || value === "") return undefined;
  if (typeof value !== "string") throw new Error("since and until are like \"3d\", \"24h\", \"yesterday\" or 2026-12-01.");
  const text = value.trim().toLowerCase();
  if (isDay(text)) return text;
  if (text === "today") return localDay(now);
  if (text === "yesterday") return localDay(new Date(now.getTime() - 86_400_000));
  const match = /^(\d{1,4})\s*([hdw])$/.exec(text);
  if (!match) throw new Error("since and until are like \"3d\", \"24h\", \"yesterday\" or 2026-12-01.");
  const hours = Number(match[1]) * (match[2] === "h" ? 1 : match[2] === "d" ? 24 : 168);
  return localDay(new Date(now.getTime() - hours * 3_600_000));
}

export interface RecallSource { label: string; owner: MemoryOwner; path: string; day?: string }

/**
 * Searches memory files for the words of a query. A line needs every word of a short query, or
 * at least half the words of a longer one; lines with more matching words rank first.
 */
export async function recall(store: MemoryStore, sources: readonly RecallSource[], query: string, range: { since?: string; until?: string }, limit: number): Promise<string> {
  const terms = [...new Set(words(query))];
  if (!terms.length) throw new Error("Give a few words to search for.");
  const needed = terms.length <= 2 ? terms.length : Math.ceil(terms.length / 2);
  const hits: { score: number; day: string; text: string }[] = [];
  for (const source of sources) {
    if (source.day && ((range.since && source.day < range.since) || (range.until && source.day > range.until))) continue;
    const { text } = await store.read(source.owner, source.path);
    for (const line of linesOf(text)) {
      const entry = parseEntry(line);
      const day = entry?.date ?? source.day;
      if ((range.since || range.until) && !day) continue;
      if (day && ((range.since && day < range.since) || (range.until && day > range.until))) continue;
      const found = new Set(words(line));
      const score = terms.filter((term) => found.has(term)).length;
      if (score >= needed) hits.push({ score, day: day ?? "", text: `[${source.label}] ${line.trim()}` });
    }
  }
  hits.sort((a, b) => b.score - a.score || b.day.localeCompare(a.day));
  if (!hits.length) return `Nothing in memory matches "${query}".`;
  let out = "", shown = 0;
  for (const hit of hits.slice(0, limit)) {
    if (out.length + hit.text.length > 8_000) break;
    out += `${hit.text}\n`; shown += 1;
  }
  return `${shown} of ${hits.length} matching notes:\n${out.trim()}`;
}

/** The entries of a file a panel lists (newest first), plus its hand-written lines count. */
export function entryList(text: string, today = localDay()): { entries: ReturnType<typeof entriesOf>; expired: string[]; other: number } {
  const entries = entriesOf(text);
  return {
    entries: entries.filter((entry) => !isExpired(entry, today)).reverse(),
    expired: entries.filter((entry) => isExpired(entry, today)).map((entry) => entry.line),
    other: linesOf(text).filter((line) => line.trim() && !parseEntry(line)).length,
  };
}
