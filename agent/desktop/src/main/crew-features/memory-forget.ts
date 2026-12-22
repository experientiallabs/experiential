import { joinLines, linesOf, parseEntry } from "./memory-entries.js";
import { ABOUT_FILE, ARCHIVE_FILE } from "./memory-ops.js";
import type { ChangeBy, JournalRow, MemoryOwner, MemoryStore } from "./memory-store.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * Forget means forget everywhere: a bot's `remove` also takes whole-word matches out of its topic
 * files and its archive, and (in its own direct chat) out of About you. Each file is its own
 * journaled change. Facts the person removed are remembered (`learned-removed.json`) so upkeep never
 * notices them again.
 */

const REMOVED_FILE = "learned-removed.json";
const REMOVED_MAX = 500;
/** At most this many lines leave one file in one call; more means the words are too broad. */
const PER_FILE_MAX = 5;

/** A fact as compared for "already removed": lowercase words, no punctuation, no "(noticed)" mark. */
export function normalFact(text: string): string {
  return text.replace(/ \(noticed\)$/, "").toLowerCase().normalize("NFKC").replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

/** Whether `line` holds `phrase` as whole words (case-insensitive, letters of any script). */
export function wholeWord(line: string, phrase: string): boolean {
  const words = phrase.trim().split(/\s+/).filter(Boolean).map((word) => word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!words.length) return false;
  return new RegExp(`(?<![\\p{L}\\p{N}])${words.join("\\s+")}(?![\\p{L}\\p{N}])`, "iu").test(line);
}

/** The lines of a file a forget takes out: whole-word matches, never headings. */
export function forgettable(text: string, phrase: string): string[] {
  return linesOf(text).filter((line) => line.trim() && !/^\s*#/.test(line) && wholeWord(line, phrase));
}

export interface ForgetHit { owner: MemoryOwner; path: string; label: string; removed: string[]; row: JournalRow | null }

/** Removes whole-word matches of `phrase` from each of `files`, one journaled change per file. Files with too many matches are skipped and named. */
export async function forgetIn(store: MemoryStore, files: readonly { owner: MemoryOwner; path: string; label: string }[], phrase: string, by: ChangeBy): Promise<{ hits: ForgetHit[]; tooMany: string[] }> {
  const hits: ForgetHit[] = [], tooMany: string[] = [];
  for (const file of files) {
    const found = forgettable((await store.read(file.owner, file.path)).text, phrase);
    if (!found.length) continue;
    if (found.length > PER_FILE_MAX) { tooMany.push(file.label); continue; }
    let removed: string[] = [];
    const { row } = await store.update(file.owner, file.path, by, (current) => {
      const lines = linesOf(current ?? "");
      removed = lines.filter((line) => found.includes(line));
      return joinLines(lines.filter((line) => !found.includes(line)));
    });
    if (removed.length) hits.push({ ...file, removed, row });
  }
  return { hits, tooMany };
}

/** Where a bot's forget reaches besides MEMORY.md: its topics and archive, and About you from its own direct chat. */
export async function forgetPlaces(store: MemoryStore, bot: MemoryOwner, ownChat: boolean): Promise<{ owner: MemoryOwner; path: string; label: string }[]> {
  return [
    ...(await store.list(bot, "topics")).map((topic) => ({ owner: bot, path: topic.path, label: `topic ${topic.name}` })),
    { owner: bot, path: ARCHIVE_FILE, label: "the archive" },
    ...(ownChat ? [{ owner: { kind: "person" } as MemoryOwner, path: ABOUT_FILE, label: "About the user" }] : []),
  ];
}

/** The facts the person removed, newest first. */
export async function removedFacts(ctx: CrewFeatureContext): Promise<string[]> {
  return ctx.readJson<string[]>(REMOVED_FILE, []);
}

/** Remembers removed facts (dated entry lines or plain texts) so upkeep does not learn them again. */
export async function rememberRemoved(ctx: CrewFeatureContext, lines: readonly string[]): Promise<void> {
  const facts = lines.map((line) => normalFact(parseEntry(line)?.text ?? line.replace(/^[-*]\s+/, ""))).filter((fact) => fact.length >= 3);
  if (!facts.length) return;
  const known = await removedFacts(ctx);
  await ctx.writeJson(REMOVED_FILE, [...new Set([...facts, ...known])].slice(0, REMOVED_MAX));
}

/** A fact the person adds on purpose is no longer blocked. */
export async function forgiveRemoved(ctx: CrewFeatureContext, text: string): Promise<void> {
  const fact = normalFact(text);
  const known = await removedFacts(ctx);
  if (known.includes(fact)) await ctx.writeJson(REMOVED_FILE, known.filter((entry) => entry !== fact));
}

/** Whether a noticed fact is one the person removed. */
export function wasRemoved(removed: readonly string[], text: string): boolean {
  const fact = normalFact(text);
  return !!fact && removed.includes(fact);
}
