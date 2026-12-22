import { randomUUID } from "node:crypto";
import type { CrewFeatureContext } from "./types.js";
import type { FilesActivity, FilesComment, FilesCommentAnchor, FilesRootKey } from "./files-types.js";

/**
 * The Files feature's own records, in its data folder: the activity log (who changed what, and
 * when) and file comments. Writes are serialized, because runs end concurrently.
 */

export const MAX_ACTIVITY = 5000;
export const MAX_COMMENTS = 500;
const COMMENT_CHARS = 4000;
const QUOTE_CHARS = 2000;

/** A selection comment's anchor, checked: the words it is about and where they came from. */
function checkedSelection(value: unknown): { quote: string; anchor: FilesCommentAnchor } | null {
  if (value === undefined || value === null) return null;
  const { quote, anchor } = value as { quote?: unknown; anchor?: { kind?: unknown; page?: unknown } };
  if (typeof quote !== "string" || !quote.trim() || quote.length > QUOTE_CHARS) throw new Error("Select up to 2,000 characters to comment on.");
  const kind = anchor?.kind;
  if (kind === "passage" || kind === "cells") return { quote: quote.trim(), anchor: { kind } };
  if (kind === "page" && Number.isInteger(anchor?.page) && (anchor!.page as number) >= 1) return { quote: quote.trim(), anchor: { kind, page: anchor!.page as number } };
  throw new Error("Choose where the comment goes.");
}

type Context = Pick<CrewFeatureContext, "readJson" | "writeJson">;
/** An attachment's text as the person sent it, kept privately in the feature's data folder. */
interface AttachmentOriginal { root: FilesRootKey; path: string; copy: string; at: number }

export class FilesStore {
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly ctx: Context) {}

  private change<T>(action: () => Promise<T>): Promise<T> {
    const next = this.writing.then(action, action);
    this.writing = next.catch(() => {});
    return next;
  }

  async activity(root?: FilesRootKey | null): Promise<FilesActivity[]> {
    const { entries } = await this.ctx.readJson<{ entries: FilesActivity[] }>("activity.json", { entries: [] });
    return root ? entries.filter((entry) => entry.root === root) : entries;
  }

  /** Adds changes to the log, dropping the oldest past the limit. */
  record(changes: Omit<FilesActivity, "id" | "at">[], at = Date.now()): Promise<void> {
    if (!changes.length) return Promise.resolve();
    return this.change(async () => {
      const entries = await this.activity();
      entries.push(...changes.map((change) => ({ id: randomUUID(), at, ...change })));
      await this.ctx.writeJson("activity.json", { entries: entries.slice(-MAX_ACTIVITY) });
    });
  }

  /** The latest change of each path of a folder. */
  async latest(root: FilesRootKey): Promise<Map<string, FilesActivity>> {
    const latest = new Map<string, FilesActivity>();
    for (const entry of await this.activity(root)) {
      if (entry.action === "deleted") latest.delete(entry.path);
      else latest.set(entry.path, entry);
      if (entry.action === "renamed" && entry.from) latest.delete(entry.from);
    }
    return latest;
  }

  /** Paths in each channel folder whose latest change a bot made: root, then paths. */
  async writtenBy(botId: string): Promise<Map<FilesRootKey, Map<string, FilesActivity>>> {
    const byRoot = new Map<FilesRootKey, Map<string, FilesActivity>>();
    for (const entry of await this.activity()) {
      const paths = byRoot.get(entry.root) ?? new Map<string, FilesActivity>();
      byRoot.set(entry.root, paths);
      if (entry.action === "deleted") { paths.delete(entry.path); continue; }
      if (entry.action === "renamed" && entry.from) paths.delete(entry.from);
      if (entry.by.kind === "bot" && entry.by.id === botId) paths.set(entry.path, entry);
      else paths.delete(entry.path);
    }
    for (const [root, paths] of byRoot) if (!paths.size) byRoot.delete(root);
    return byRoot;
  }

  /** Moves recorded history along with a renamed file or folder. */
  rename(root: FilesRootKey, from: string, to: string): Promise<void> {
    return this.change(async () => {
      const move = (path: string) => path === from ? to : path.startsWith(`${from}/`) ? `${to}${path.slice(from.length)}` : path;
      const entries = (await this.activity()).map((entry) => entry.root === root ? { ...entry, path: move(entry.path) } : entry);
      await this.ctx.writeJson("activity.json", { entries });
      const comments = (await this.comments()).map((comment) => comment.root === root ? { ...comment, path: move(comment.path) } : comment);
      await this.ctx.writeJson("comments.json", { comments });
    });
  }

  /** Forgets a removed bot's or channel's folder. */
  forget(root: FilesRootKey): Promise<void> {
    return this.change(async () => {
      await this.ctx.writeJson("activity.json", { entries: (await this.activity()).filter((entry) => entry.root !== root) });
      await this.ctx.writeJson("comments.json", { comments: (await this.comments()).filter((comment) => comment.root !== root) });
      await this.ctx.writeJson("originals.json", { entries: (await this.originalEntries()).filter((entry) => entry.root !== root) });
    });
  }

  private async originalEntries(): Promise<AttachmentOriginal[]> {
    return (await this.ctx.readJson<{ entries: AttachmentOriginal[] }>("originals.json", { entries: [] })).entries;
  }

  /** The kept original of each attachment of a folder: path, then the copy's id. */
  async originals(root: FilesRootKey): Promise<Map<string, string>> {
    return new Map((await this.originalEntries()).filter((entry) => entry.root === root).map((entry) => [entry.path, entry.copy]));
  }

  /** Remembers the copy of an attachment as the person sent it; a path keeps its first original. */
  keepOriginals(root: FilesRootKey, copies: Map<string, string>, at = Date.now()): Promise<void> {
    if (!copies.size) return Promise.resolve();
    return this.change(async () => {
      const entries = await this.originalEntries();
      const known = new Set(entries.filter((entry) => entry.root === root).map((entry) => entry.path));
      for (const [path, copy] of copies) if (!known.has(path)) entries.push({ root, path, copy, at });
      await this.ctx.writeJson("originals.json", { entries: entries.slice(-MAX_ACTIVITY) });
    });
  }

  async comments(root?: FilesRootKey | null): Promise<FilesComment[]> {
    const { comments } = await this.ctx.readJson<{ comments: FilesComment[] }>("comments.json", { comments: [] });
    return root ? comments.filter((comment) => comment.root === root) : comments;
  }

  addComment(root: FilesRootKey, path: string, line: number | null, text: unknown, selection?: unknown): Promise<FilesComment> {
    if (typeof text !== "string" || !text.trim()) throw new Error("Write a comment.");
    if (text.length > COMMENT_CHARS) throw new Error("This comment is too long.");
    if (line !== null && (!Number.isInteger(line) || line < 1 || line > 10_000_000)) throw new Error("Choose a line of the file.");
    const picked = checkedSelection(selection);
    return this.change(async () => {
      const comments = await this.comments();
      if (comments.filter((comment) => comment.state !== "resolved").length >= MAX_COMMENTS) throw new Error("There are too many open comments. Resolve some first.");
      const comment: FilesComment = { id: randomUUID(), root, path, ...(line ? { line } : {}), ...(picked ?? {}), text: text.trim(), createdAt: Date.now(), state: "open" };
      // Resolved comments make room first, oldest first.
      const kept = [...comments, comment];
      for (let index = kept.findIndex((entry) => entry.state === "resolved"); kept.length > MAX_COMMENTS * 2 && index !== -1; index = kept.findIndex((entry) => entry.state === "resolved")) kept.splice(index, 1);
      await this.ctx.writeJson("comments.json", { comments: kept });
      return comment;
    });
  }

  updateComment(id: unknown, update: (comment: FilesComment) => FilesComment | null): Promise<void> {
    return this.change(async () => {
      const comments = await this.comments();
      const index = comments.findIndex((comment) => comment.id === id);
      if (index === -1) throw new Error("This comment no longer exists.");
      const next = update(comments[index]!);
      if (next) comments[index] = next; else comments.splice(index, 1);
      await this.ctx.writeJson("comments.json", { comments });
    });
  }
}
