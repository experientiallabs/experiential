import { createHash, randomUUID } from "node:crypto";
import { mkdir, readdir, readFile, rm, stat } from "node:fs/promises";
import { join } from "node:path";
import { FILE_MAX_CHARS, joinLines, linesOf } from "./memory-entries.js";
import { redactSecrets, writeTextAtomic } from "./knowledge-io.js";

/**
 * Memory files on disk, below the memory feature's data folder:
 *
 *   bots/<botId>/MEMORY.md, archive.md, topics/<slug>.md, log/YYYY-MM-DD.md, threads/<conversationId>.md
 *   channels/<channelId>/MEMORY.md, archive.md   (team memory)
 *   person/ABOUT.md                               (what every bot knows about the user)
 *
 * Every write is redacted, atomic and owner-only, serialized per owner, and journaled (except the
 * daily logs) so any one change can be undone.
 */

export type MemoryOwner = { kind: "bot" | "channel"; id: string } | { kind: "person" };
/** Who changed a file and where: the journal's row text. */
/** `outside`: the file changed on disk without the app (a text editor, a sync tool). */
export interface ChangeBy { who: string; source: "panel" | "chat" | "tidy" | "undo" | "noticed" | "organized" | "accepted" | "outside" }

export interface JournalRow {
  id: string;
  at: string;
  who: string;
  source: ChangeBy["source"];
  path: string;
  added: number;
  removed: number;
  /** The file before and after, kept for Undo while small; null when the file did not exist. */
  before: string | null;
  after: string | null;
  undoable: boolean;
  undone?: string;
}

export interface FileRead { text: string; hash: string; exists: boolean }

/** The file changed since the editor read it. Carries the current version so nothing is lost. */
export class MemoryConflict extends Error {
  constructor(readonly current: FileRead) { super("This file changed while you were editing."); }
}

const ID = /^[A-Za-z0-9][A-Za-z0-9-]{0,63}$/;
const PATHS: Record<MemoryOwner["kind"], RegExp> = {
  bot: /^(?:MEMORY\.md|archive\.md|topics\/[a-z0-9][a-z0-9.-]{0,62}\.md|log\/\d{4}-\d{2}-\d{2}\.md|threads\/[A-Za-z0-9-]{1,64}\.md)$/,
  channel: /^(?:MEMORY\.md|archive\.md)$/,
  person: /^ABOUT\.md$/,
};
const JOURNAL_MAX = 200;
const UNDO_MAX_CHARS = 64_000;

export const hashOf = (text: string): string => createHash("sha256").update(text).digest("hex").slice(0, 16);
export const ownerKey = (owner: MemoryOwner): string => (owner.kind === "person" ? "person" : `${owner.kind}:${owner.id}`);

/** A topic's file name from what the user typed, or null when the name has nothing usable. */
export function topicSlug(name: string): string | null {
  if (!/^[\p{L}\p{N} .-]{1,60}$/u.test(name.trim()) || name.trim().startsWith(".")) return null;
  const slug = name.trim().toLowerCase().replace(/\.md$/, "").replace(/\s+/g, "-").replace(/[^a-z0-9.-]/g, "").replace(/^[.-]+/, "");
  return slug ? slug.slice(0, 63) : null;
}

function counts(lines: readonly string[]): Map<string, number> {
  const map = new Map<string, number>();
  for (const line of lines) map.set(line, (map.get(line) ?? 0) + 1);
  return map;
}
/** Lines in `a` beyond their count in `b`, in `a`'s order, with their index in `a`. */
export function extra(a: readonly string[], b: readonly string[]): { line: string; index: number }[] {
  const remaining = counts(b);
  return a.flatMap((line, index) => {
    const left = remaining.get(line) ?? 0;
    if (left > 0) { remaining.set(line, left - 1); return []; }
    return [{ line, index }];
  });
}
export function diffCounts(before: string | null, after: string | null): { added: number; removed: number } {
  const a = linesOf(before ?? ""), b = linesOf(after ?? "");
  return { added: extra(b, a).length, removed: extra(a, b).length };
}

/**
 * Takes back one change while keeping what was written later: lines it added are removed, lines
 * it removed are put back near where they were. Null when later edits touched the same lines.
 */
export function revert(row: Pick<JournalRow, "before" | "after">, current: string | null): { text: string | null } | null {
  if (row.before === null) return current !== null && current === row.after ? { text: null } : null;
  if (row.after === null) return current === null ? { text: row.before } : null;
  if (current === null) return null;
  const before = linesOf(row.before), after = linesOf(row.after);
  const lines = linesOf(current);
  for (const { line } of extra(after, before)) {
    const index = lines.indexOf(line);
    if (index < 0) return null;
    lines.splice(index, 1);
  }
  for (const { line, index } of extra(before, after)) lines.splice(Math.min(index, lines.length), 0, line);
  return { text: joinLines(lines) };
}

export class MemoryStore {
  private readonly locks = new Map<string, Promise<unknown>>();
  constructor(readonly root: string) {}

  dir(owner: MemoryOwner): string {
    if (owner.kind === "person") return join(this.root, "person");
    if (!ID.test(owner.id)) throw new Error("That bot or channel id is not valid.");
    return join(this.root, owner.kind === "bot" ? "bots" : "channels", owner.id);
  }
  path(owner: MemoryOwner, rel: string): string {
    if (!PATHS[owner.kind].test(rel)) throw new Error(`"${rel}" is not a memory file.`);
    return join(this.dir(owner), rel);
  }

  /** Runs `action` after every earlier write of this owner finished. */
  private serial<T>(owner: MemoryOwner, action: () => Promise<T>): Promise<T> {
    const key = ownerKey(owner);
    const next = (this.locks.get(key) ?? Promise.resolve()).catch(() => {}).then(action);
    this.locks.set(key, next);
    void next.finally(() => { if (this.locks.get(key) === next) this.locks.delete(key); }).catch(() => {});
    return next;
  }

  async read(owner: MemoryOwner, rel: string): Promise<FileRead> {
    try {
      const text = await readFile(this.path(owner, rel), "utf8");
      return { text, hash: hashOf(text), exists: true };
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return { text: "", hash: hashOf(""), exists: false };
      throw error;
    }
  }

  /** Files of a folder below the owner (`topics`, `log`, `threads`), newest first for logs. */
  async list(owner: MemoryOwner, folder: "topics" | "log" | "threads"): Promise<{ path: string; name: string; bytes: number; modified: string }[]> {
    let names: string[];
    try { names = await readdir(join(this.dir(owner), folder)); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return []; throw error; }
    const files = await Promise.all(names.filter((name) => name.endsWith(".md")).map(async (name) => {
      const info = await stat(join(this.dir(owner), folder, name));
      return { path: `${folder}/${name}`, name: name.slice(0, -3), bytes: info.size, modified: info.mtime.toISOString() };
    }));
    return files.sort((a, b) => (folder === "log" ? b.name.localeCompare(a.name) : a.name.localeCompare(b.name)));
  }

  /**
   * Changes one file: `edit` gets the current text (null when missing) and returns the next text
   * (null deletes it). The result is redacted, capped, written atomically and journaled.
   */
  async update<T = undefined>(owner: MemoryOwner, rel: string, by: ChangeBy, edit: (current: string | null) => { text: string | null; result?: T } | string | null,
    options: { journal?: boolean; expectedHash?: string } = {}): Promise<{ row: JournalRow | null; result?: T; text: string | null }> {
    const path = this.path(owner, rel);
    return this.serial(owner, async () => {
      const current = await this.read(owner, rel);
      if (options.expectedHash !== undefined && options.expectedHash !== current.hash) throw new MemoryConflict(current);
      const before = current.exists ? current.text : null;
      const edited = edit(before);
      const outcome = typeof edited === "object" && edited !== null ? edited : { text: edited };
      let after = outcome.text === null ? null : redactSecrets(outcome.text);
      if (after !== null && after.length > FILE_MAX_CHARS) throw new Error(`A memory file holds at most ${FILE_MAX_CHARS / 1000} KB. Move some notes into a topic file.`);
      if (after === before) return { row: null, result: outcome.result, text: after };
      if (after === null) await rm(path, { force: true });
      else await writeTextAtomic(path, after);
      const row = options.journal === false ? null : await this.record(owner, rel, by, before, after);
      return { row, result: outcome.result, text: after };
    });
  }

  async remove(owner: MemoryOwner, rel: string, by: ChangeBy): Promise<JournalRow | null> {
    if (rel === "MEMORY.md") throw new Error("MEMORY.md can be emptied but not deleted.");
    return (await this.update(owner, rel, by, () => null)).row;
  }

  /** Appends a line to a file without journaling it (daily logs). */
  async append(owner: MemoryOwner, rel: string, line: string): Promise<void> {
    await this.update(owner, rel, { who: "", source: "chat" }, (current) => {
      const next = `${current ?? ""}${current && !current.endsWith("\n") ? "\n" : ""}${line}\n`;
      return next.length > FILE_MAX_CHARS ? current : next;
    }, { journal: false });
  }

  private journalPath(owner: MemoryOwner): string { return join(this.dir(owner), "journal.json"); }

  async journal(owner: MemoryOwner): Promise<JournalRow[]> {
    try { return JSON.parse(await readFile(this.journalPath(owner), "utf8")) as JournalRow[]; }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return []; throw error; }
  }
  private async saveJournal(owner: MemoryOwner, rows: JournalRow[]): Promise<void> {
    await writeTextAtomic(this.journalPath(owner), JSON.stringify(rows.slice(0, JOURNAL_MAX)));
  }
  private async record(owner: MemoryOwner, rel: string, by: ChangeBy, before: string | null, after: string | null): Promise<JournalRow> {
    const small = (before?.length ?? 0) <= UNDO_MAX_CHARS && (after?.length ?? 0) <= UNDO_MAX_CHARS;
    const row: JournalRow = { id: randomUUID().slice(0, 8), at: new Date().toISOString(), who: by.who, source: by.source, path: rel, ...diffCounts(before, after),
      before: small ? before : null, after: small ? after : null, undoable: small };
    await this.saveJournal(owner, [row, ...await this.journal(owner)]);
    return row;
  }

  /** Undoes one journal row, or explains why it cannot. The undo is journaled too. */
  async undo(owner: MemoryOwner, id: string, who: string): Promise<{ ok: true; path: string } | { ok: false; reason: string }> {
    const row = (await this.journal(owner)).find((entry) => entry.id === id);
    if (!row) return { ok: false, reason: "That change is no longer in the journal." };
    if (row.undone) return { ok: false, reason: "That change was already undone." };
    if (!row.undoable) return { ok: false, reason: "That change was too large to keep a copy of." };
    let refused = false;
    await this.update(owner, row.path, { who, source: "undo" }, (current) => {
      const reverted = revert(row, current);
      if (!reverted) { refused = true; return current; }
      return reverted.text;
    });
    if (refused) return { ok: false, reason: "Later changes edited the same lines." };
    await this.serial(owner, async () => {
      const rows = await this.journal(owner);
      await this.saveJournal(owner, rows.map((entry) => (entry.id === id ? { ...entry, undone: new Date().toISOString() } : entry)));
    });
    return { ok: true, path: row.path };
  }

  /**
   * Journals edits made outside the app: each file whose text differs from what its newest journal
   * row left is recorded as one "outside" change (undoable while small). Files the journal never saw,
   * and daily logs, are skipped. Returns how many were recorded.
   */
  async noticeOutside(owner: MemoryOwner, paths: readonly string[]): Promise<number> {
    let count = 0;
    for (const rel of paths) {
      if (!PATHS[owner.kind].test(rel) || rel.startsWith("log/")) continue;
      count += await this.serial(owner, async () => {
        const last = (await this.journal(owner)).find((row) => row.path === rel);
        if (!last || !last.undoable) return 0;
        const current = await this.read(owner, rel);
        const now = current.exists ? current.text : null;
        if (now === last.after) return 0;
        await this.record(owner, rel, { who: "", source: "outside" }, last.after, now);
        return 1;
      });
    }
    return count;
  }

  async removeOwner(owner: MemoryOwner): Promise<void> {
    await this.serial(owner, () => rm(this.dir(owner), { recursive: true, force: true }));
  }
  async ensure(owner: MemoryOwner): Promise<string> {
    const dir = this.dir(owner);
    await mkdir(dir, { recursive: true, mode: 0o700 });
    return dir;
  }
}
