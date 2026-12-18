import { constants } from "node:fs";
import { lstat, open, readdir, rename, rm, stat, unlink, utimes, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { CrewRoster } from "../../shared.js";
import { checkedId } from "../storage.js";
import type { ProfilePaths } from "./backup.js";

/**
 * How much disk Crew uses, per bot and channel, and the optional cleanup of old run event logs.
 * A run's event log (`runs/<run>/events.jsonl`) is what the chat shows for that turn; the bot's
 * memory of the conversation is its transcript, which cleanup never touches.
 */
const MAX_ENTRIES = 400_000;

async function sizeOf(path: string, budget = { entries: MAX_ENTRIES }): Promise<number> {
  if (budget.entries-- <= 0) return 0;
  const info = await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return null; throw error; });
  if (!info) return 0;
  if (info.isSymbolicLink()) return 0;
  if (!info.isDirectory()) return info.isFile() ? info.size : 0;
  let total = 0;
  for (const name of await readdir(path).catch(() => [] as string[])) total += await sizeOf(join(path, name), budget);
  return total;
}

/** A conversation's event logs: every run's `events.jsonl`. */
async function eventLogs(paths: ProfilePaths, conversationId: string): Promise<string[]> {
  const runs = join(paths.conversations, checkedId(conversationId), "runs");
  const names = await readdir(runs).catch(() => [] as string[]);
  return names.filter((name) => /^[a-f\d-]{36}$/.test(name)).map((name) => join(runs, name, "events.jsonl"));
}

export interface ChatUsage { kind: "bot" | "channel"; id: string; name: string; history: number; files: number; logs: number }
export interface StorageUsage {
  measuredAt: number;
  chats: ChatUsage[];
  /** Every chat's run history and transcript, plus their skills. */
  history: number;
  /** Files in bots' and channels' private folders. */
  files: number;
  /** The part of `history` that is run event logs. */
  logs: number;
  /** Crew's settings and feature data, and the app's own skills. */
  other: number;
}

/** Measures Crew's folders. `workspace(id)` is a private conversation's folder, or null for a project folder. */
export async function measureStorage(paths: ProfilePaths, roster: CrewRoster, workspace: (conversationId: string) => string | null): Promise<StorageUsage> {
  const chats: ChatUsage[] = [];
  const records = [...roster.bots.map((bot) => ({ kind: "bot" as const, id: bot.id, name: bot.name, conversationId: bot.conversationId })),
    ...roster.channels.map((channel) => ({ kind: "channel" as const, id: channel.id, name: channel.name, conversationId: channel.conversationId }))];
  for (const record of records) {
    const history = await sizeOf(join(paths.conversations, checkedId(record.conversationId)));
    const folder = workspace(record.conversationId);
    const files = folder ? await sizeOf(folder) : 0;
    let logs = 0;
    for (const log of await eventLogs(paths, record.conversationId)) logs += await sizeOf(log);
    chats.push({ kind: record.kind, id: record.id, name: record.name, history, files, logs });
  }
  chats.sort((a, b) => (b.history + b.files) - (a.history + a.files));
  const other = await sizeOf(paths.crew) + await sizeOf(paths.skills);
  return { measuredAt: Date.now(), chats, other,
    history: chats.reduce((sum, chat) => sum + chat.history, 0), files: chats.reduce((sum, chat) => sum + chat.files, 0), logs: chats.reduce((sum, chat) => sum + chat.logs, 0) };
}

/** Event log cleanup, off until the user sets a limit. */
export interface LogCleanup {
  /** Delete the event logs of runs that finished more than this many days ago (1 to 3650). */
  deleteAfterDays: number | null;
  /** Trim any event log larger than this many MiB to its newest half (0.25 to 4096). */
  trimMiB: number | null;
}
export const NO_CLEANUP: LogCleanup = { deleteAfterDays: null, trimMiB: null };

export function checkedCleanup(value: unknown): LogCleanup {
  const input = (value ?? {}) as Record<string, unknown>;
  const days = input.deleteAfterDays;
  const mib = input.trimMiB;
  if (days !== null && (typeof days !== "number" || !Number.isInteger(days) || days < 1 || days > 3650)) throw new Error("Delete event logs after 1 to 3,650 days.");
  if (mib !== null && (typeof mib !== "number" || !Number.isFinite(mib) || mib < 0.25 || mib > 4096)) throw new Error("Trim event logs to between 0.25 and 4,096 MiB.");
  return { deleteAfterDays: days as number | null, trimMiB: mib as number | null };
}

export interface CleanupResult { removed: number; trimmed: number; freed: number }

/** Keeps the newest `keep` bytes of a log, starting on a whole line, under the same name. */
async function trimToTail(path: string, keep: number): Promise<number> {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  let tail: Buffer;
  let size: number;
  try {
    const info = await file.stat();
    if (!info.isFile()) return 0;
    size = info.size;
    const start = Math.max(0, size - keep);
    tail = Buffer.alloc(size - start);
    const { bytesRead } = await file.read(tail, 0, tail.length, start);
    if (bytesRead !== tail.length) return 0;
  } finally { await file.close(); }
  const newline = tail.indexOf(0x0a);
  // One record longer than the window: leave the log alone rather than cut it.
  if (newline === -1 || newline + 1 >= tail.length) return 0;
  const kept = tail.subarray(newline + 1);
  const temporary = `${path}.trim`;
  try {
    await writeFile(temporary, kept, { mode: 0o600, flag: "wx" });
    const { mtime } = await stat(path);
    await rename(temporary, path);
    await utimes(path, new Date(), mtime);
  } catch (error) {
    await rm(temporary, { force: true });
    throw error;
  }
  return size - kept.length;
}

/**
 * Applies the cleanup to Crew's conversations. A chat that is working or has an unread reply is
 * left alone, and so is the newest run of every chat. Transcripts, skills and files are never touched.
 */
export async function cleanupLogs(paths: ProfilePaths, roster: CrewRoster, settings: LogCleanup, busy: ReadonlySet<string>, runsOf: (conversationId: string) => string[], now = Date.now()): Promise<CleanupResult> {
  const result: CleanupResult = { removed: 0, trimmed: 0, freed: 0 };
  if (settings.deleteAfterDays === null && settings.trimMiB === null) return result;
  const chats = [...roster.bots, ...roster.channels].filter((chat) => !chat.unread && !busy.has(chat.conversationId));
  const cutoff = settings.deleteAfterDays === null ? null : now - settings.deleteAfterDays * 86_400_000;
  const cap = settings.trimMiB === null ? null : Math.floor(settings.trimMiB * 1024 * 1024);
  for (const chat of chats) {
    const runs = runsOf(chat.conversationId);
    const newest = runs.at(-1);
    for (const runId of runs) {
      if (runId === newest) continue;
      const path = join(paths.conversations, checkedId(chat.conversationId), "runs", checkedId(runId), "events.jsonl");
      const info = await lstat(path).catch(() => null);
      if (!info?.isFile()) continue;
      if (cutoff !== null && info.mtimeMs < cutoff) {
        await unlink(path);
        result.removed += 1;
        result.freed += info.size;
      } else if (cap !== null && info.size > cap) {
        const freed = await trimToTail(path, Math.max(1, Math.floor(cap / 2)));
        if (freed > 0) { result.trimmed += 1; result.freed += freed; }
      }
    }
  }
  return result;
}
