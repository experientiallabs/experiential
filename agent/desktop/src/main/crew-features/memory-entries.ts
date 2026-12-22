import { redactSecrets } from "./knowledge-io.js";

/**
 * The memory file grammar. A memory file is plain markdown; each fact is one bullet line:
 *
 *   - 2026-12-17 · Prefers short answers · until 2027-01-31 · by Nova · pinned
 *
 * The date and text are required; `until`, `by` and `pinned` are optional trailing fields.
 * Any other line (a heading, a hand-written note) is kept as written and always loads.
 */

/** What of a bot's MEMORY.md goes into every conversation: the first lines up to both limits. */
export const MEMORY_MAX_LINES = 200;
export const MEMORY_MAX_CHARS = 8_000;
/** A channel's team memory and a conversation's own notes have smaller budgets. */
export const TEAM_MAX_CHARS = 6_000;
export const THREAD_MAX_CHARS = 4_000;
/** One fact: one line of at most this many characters. */
export const ENTRY_MAX_CHARS = 1_000;
/** Topic files, logs and the archive are read on demand, never all at once. */
export const FILE_MAX_CHARS = 256_000;

const DAY = /^\d{4}-\d{2}-\d{2}$/;
const ENTRY = /^- (\d{4}-\d{2}-\d{2}) · (.+)$/;

export interface MemoryEntry {
  /** The line exactly as stored: its identity for Forget, Pin and Undo. */
  line: string;
  date: string;
  text: string;
  until?: string;
  by?: string;
  pinned?: boolean;
  /** Team memory: what the fact is about. */
  kind?: TeamKind;
}
export const TEAM_KINDS = ["person", "place", "decision", "term"] as const;
export type TeamKind = (typeof TEAM_KINDS)[number];

export const isDay = (value: unknown): value is string => typeof value === "string" && DAY.test(value) && !Number.isNaN(Date.parse(value));

/** Parses one bullet line, or null for any other line. */
export function parseEntry(line: string): MemoryEntry | null {
  const match = ENTRY.exec(line.trimEnd());
  if (!match) return null;
  const parts = match[2]!.split(" · ");
  const entry: MemoryEntry = { line: line.trimEnd(), date: match[1]!, text: "" };
  while (parts.length > 1) {
    const last = parts.at(-1)!;
    if (last === "pinned") entry.pinned = true;
    else if (/^kind (person|place|decision|term)$/.test(last)) entry.kind = last.slice(5) as TeamKind;
    else if (/^until \d{4}-\d{2}-\d{2}$/.test(last)) entry.until = last.slice(6);
    else if (/^by \S.{0,60}$/.test(last)) entry.by = last.slice(3);
    else break;
    parts.pop();
  }
  entry.text = parts.join(" · ");
  return entry;
}

/**
 * Text cut to at most `max` characters (code points, so a pair of surrogates is never split), at the
 * last word boundary when one is close, with an ellipsis.
 */
export function shorten(text: string, max: number): string {
  const chars = [...text];
  if (chars.length <= max) return text;
  const cut = chars.slice(0, Math.max(1, max - 1)).join("");
  const space = cut.search(/\s\S*$/);
  return `${(space > cut.length * 0.6 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

/** One fact as a single, redacted, capped line of text. */
export function cleanText(text: string): string {
  return shorten(redactSecrets(text).replace(/\s+/g, " ").replace(/·/g, ",").trim(), ENTRY_MAX_CHARS);
}

export function formatEntry(entry: Omit<MemoryEntry, "line">): string {
  return [`- ${entry.date} · ${cleanText(entry.text)}`, entry.until ? `until ${entry.until}` : "", entry.kind ? `kind ${entry.kind}` : "", entry.by ? `by ${cleanText(entry.by)}` : "", entry.pinned ? "pinned" : ""]
    .filter(Boolean).join(" · ");
}

/** An entry whose `until` day has passed stops loading the day after. */
export const isExpired = (entry: MemoryEntry | null, today: string): boolean => !!entry?.until && entry.until < today;

/** The lines of a file without trailing blank lines. */
export function linesOf(text: string): string[] {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  while (lines.length && !lines.at(-1)!.trim()) lines.pop();
  return lines;
}

export const joinLines = (lines: readonly string[]): string => (lines.length ? `${lines.join("\n")}\n` : "");

export function entriesOf(text: string): MemoryEntry[] {
  return linesOf(text).flatMap((line) => parseEntry(line) ?? []);
}

export interface LoadResult {
  /** The text that goes into the prompt. */
  text: string;
  /** Lines and characters that would load if nothing were cut, expired lines left out. */
  lines: number;
  chars: number;
  loadedLines: number;
  loadedChars: number;
  /** Lines past either limit, not loaded. */
  cutLines: number;
  expired: number;
}

/**
 * The part of a memory file that loads: expired entries left out, pinned entries first (team
 * memory), then lines in order until either limit would be passed.
 */
export function loadable(text: string, today: string, limits: { maxChars: number; maxLines?: number }): LoadResult {
  const all = linesOf(text);
  const live = all.filter((line) => !isExpired(parseEntry(line), today));
  const ordered = [...live.filter((line) => parseEntry(line)?.pinned), ...live.filter((line) => !parseEntry(line)?.pinned)];
  const maxLines = limits.maxLines ?? Number.POSITIVE_INFINITY;
  const kept: string[] = [];
  let chars = 0;
  for (const line of ordered) {
    const size = line.length + 1;
    if (kept.length >= maxLines || chars + size > limits.maxChars) break;
    kept.push(line); chars += size;
  }
  const total = ordered.reduce((sum, line) => sum + line.length + 1, 0);
  return { text: kept.join("\n").trim(), lines: ordered.length, chars: total, loadedLines: kept.length, loadedChars: chars, cutLines: ordered.length - kept.length, expired: all.length - live.length };
}

/** Words for search: lowercase letters and digits, keeping `c++`, `eu-west-1` and apostrophes whole. */
export function words(text: string): string[] {
  return (text.toLowerCase().match(/[\p{L}\p{N}][\p{L}\p{N}'+#.-]*[\p{L}\p{N}+#]|[\p{L}\p{N}]/gu) ?? []).filter((word) => !STOP.has(word));
}
const STOP = new Set(["the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "it", "my", "me", "i", "you", "your", "at", "by", "with", "that", "this", "be", "what", "about",
  "when", "does", "do", "did", "its", "which", "we", "our", "how", "can", "could", "would", "should", "will", "there", "they", "them", "from", "has", "have", "had",
  "not", "but", "if", "so", "as", "was", "were", "who", "why", "where", "any", "some", "just", "also", "than", "then", "into", "out", "up"]);

/** Lines that contain a phrase, case-insensitively. */
export function matching(lines: readonly string[], phrase: string): number[] {
  const needle = phrase.toLowerCase().replace(/\s+/g, " ").trim();
  if (!needle) return [];
  return lines.flatMap((line, index) => (line.toLowerCase().replace(/\s+/g, " ").includes(needle) ? [index] : []));
}

/**
 * Tidy-up without a model: expired entries move to the archive, and exact duplicates (same text)
 * keep only the newest. Hand-written lines are never touched.
 */
export function tidy(text: string, today: string): { kept: string; archived: string[]; merged: number } {
  const lines = linesOf(text);
  const archived: string[] = [];
  const newest = new Map<string, number>();
  lines.forEach((line, index) => {
    const entry = parseEntry(line);
    if (!entry || isExpired(entry, today)) return;
    const key = entry.text.toLowerCase();
    const previous = newest.get(key);
    if (previous === undefined || parseEntry(lines[previous]!)!.date <= entry.date) newest.set(key, index);
  });
  let merged = 0;
  const kept = lines.filter((line, index) => {
    const entry = parseEntry(line);
    if (!entry) return true;
    if (isExpired(entry, today)) { archived.push(line); return false; }
    if (newest.get(entry.text.toLowerCase()) !== index) { merged += 1; return false; }
    return true;
  });
  return { kept: joinLines(kept), archived, merged };
}
