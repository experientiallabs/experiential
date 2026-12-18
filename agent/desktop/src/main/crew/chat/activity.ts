import { lstat, mkdir, readdir, readFile, realpath, rename, rm, stat, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import type { PutBackResult, SnapshotGap, TurnChanges, TurnFile } from "../../../crew-chat-activity-types.js";
import type { ToolRequest } from "../../../shared.js";
import type { RunListener } from "../../service.js";
import type { ChatPart } from "./parts.js";

/** What the activity part needs from the app. */
export interface ActivityDeps { workingDirectory(conversationId: string): Promise<string> }

/** What the chat feature hands the part beside `ActivityDeps`. */
export interface ActivityHost {
  /** `<app data>/crew/chat/activity`. */
  root: string;
  /** Registers the run listener whose `beforeTool` takes the copies. */
  listen(listener: RunListener): void;
  isWorking(conversationId: string): boolean;
}

export const SNAPSHOT_FILE_BYTES = 25 * 1024 * 1024;
export const SNAPSHOT_RUN_BYTES = 200 * 1024 * 1024;
export const SNAPSHOT_MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000;
const WRITING_TOOLS = new Set(["write", "edit"]);
const ID = /^[\w-]{1,128}$/;
const COMMANDS = 200;

interface Entry {
  /** Inside the working folder, forward slashes; as the tool gave it for a path outside the folder. */
  path: string;
  existed: boolean;
  bytes: number;
  blob?: string;
  gap?: SnapshotGap;
}
interface RunIndex {
  version: 1;
  createdAt: number;
  /** Bytes of the copies kept before the turn's changes. */
  total: number;
  files: Entry[];
  commands: string[];
  /** The turn's own versions, saved while its files are put back. */
  after?: Entry[];
}

const empty = (now: number): RunIndex => ({ version: 1, createdAt: now, total: 0, files: [], commands: [] });
const missing = (error: unknown) => (error as NodeJS.ErrnoException).code === "ENOENT" || (error as NodeJS.ErrnoException).code === "ENOTDIR";

/** The real folder of `path`, following symlinks of the part that exists. */
async function realOf(path: string): Promise<string> {
  try { return await realpath(path); } catch (error) {
    if (!missing(error)) throw error;
    const parent = dirname(path);
    if (parent === path) return path;
    return join(await realOf(parent), basename(path));
  }
}

/**
 * Where a tool's `path` lands inside `workdir` (`@` prefix and `~` as the tool reads them), as
 * `{ real, rel }`; null for a path outside the folder.
 */
export async function insideFolder(workdir: string, raw: string): Promise<{ real: string; rel: string } | null> {
  let path = raw.trim().replace(/^@/, "");
  if (path === "~" || path.startsWith("~/")) path = join(homedir(), path.slice(1));
  const root = await realpath(workdir);
  const real = await realOf(resolve(workdir, path));
  const rel = relative(root, real);
  if (!rel || rel.startsWith("..") || isAbsolute(rel)) return null;
  return { real, rel: rel.split(sep).join("/") };
}

/** Copies of files before a bot's writes, by conversation and run, and putting them back. */
export class SnapshotStore {
  private readonly chains = new Map<string, Promise<unknown>>();
  constructor(readonly root: string, private readonly limits = { file: SNAPSHOT_FILE_BYTES, run: SNAPSHOT_RUN_BYTES }, private readonly now = () => Date.now()) {}

  private dir(conversationId: string, runId: string): string {
    if (!ID.test(conversationId) || !ID.test(runId)) throw new Error("Unknown turn.");
    return join(this.root, conversationId, runId);
  }
  /** One change at a time per run, so parallel tool calls keep the first copy of each file. */
  private serial<T>(key: string, action: () => Promise<T>): Promise<T> {
    const next = (this.chains.get(key) ?? Promise.resolve()).then(action, action);
    const settled = next.catch(() => {});
    this.chains.set(key, settled);
    void settled.then(() => { if (this.chains.get(key) === settled) this.chains.delete(key); });
    return next;
  }
  private async read(dir: string): Promise<RunIndex | null> {
    try { return JSON.parse(await readFile(join(dir, "index.json"), "utf8")) as RunIndex; } catch (error) {
      if (missing(error)) return null;
      throw error;
    }
  }
  private async write(dir: string, index: RunIndex): Promise<void> {
    await mkdir(dir, { recursive: true, mode: 0o700 });
    const temporary = join(dir, `index.${process.pid}.tmp`);
    await writeFile(temporary, JSON.stringify(index), { mode: 0o600 });
    await rename(temporary, join(dir, "index.json"));
  }

  /** Keeps a copy of the file a write or edit names, once per run; notes a shell command. */
  record(conversationId: string, runId: string, workdir: string, request: Pick<ToolRequest, "tool" | "arguments">): Promise<void> {
    const raw = request.arguments.path ?? request.arguments.file_path;
    const command = request.arguments.command;
    if (request.tool === "bash" && typeof command === "string") {
      const dir = this.dir(conversationId, runId);
      return this.serial(dir, async () => {
        const index = await this.read(dir) ?? empty(this.now());
        if (index.commands.length < COMMANDS) index.commands.push(command.slice(0, 2000));
        await this.write(dir, index);
      });
    }
    if (!WRITING_TOOLS.has(request.tool) || typeof raw !== "string" || !raw.trim()) return Promise.resolve();
    const dir = this.dir(conversationId, runId);
    return this.serial(dir, async () => {
      const index = await this.read(dir) ?? empty(this.now());
      const target = await insideFolder(workdir, raw);
      if (!target) {
        if (!index.files.some((entry) => entry.gap === "outside" && entry.path === raw)) index.files.push({ path: raw, existed: true, bytes: 0, gap: "outside" });
        await this.write(dir, index);
        return;
      }
      if (index.files.some((entry) => entry.path === target.rel)) return;
      index.files.push(await this.copy(dir, `${index.files.length}.before`, target, index, true));
      await this.write(dir, index);
    });
  }

  /** Copies `target` into `dir/blob` when it fits; counts the bytes against the run's total when `count`. */
  private async copy(dir: string, blob: string, target: { real: string; rel: string }, index: RunIndex, count: boolean): Promise<Entry> {
    let size: number;
    try {
      const info = await lstat(target.real);
      if (!info.isFile()) return { path: target.rel, existed: true, bytes: 0, gap: "unreadable" };
      size = info.size;
    } catch (error) {
      if (missing(error)) return { path: target.rel, existed: false, bytes: 0 };
      return { path: target.rel, existed: true, bytes: 0, gap: "unreadable" };
    }
    if (size > this.limits.file) return { path: target.rel, existed: true, bytes: size, gap: "too-large" };
    if (count && index.total + size > this.limits.run) return { path: target.rel, existed: true, bytes: size, gap: "run-limit" };
    try {
      const bytes = await readFile(target.real);
      await mkdir(dir, { recursive: true, mode: 0o700 });
      await writeFile(join(dir, blob), bytes, { mode: 0o600 });
      if (count) index.total += bytes.length;
      return { path: target.rel, existed: true, bytes: bytes.length, blob };
    } catch {
      return { path: target.rel, existed: true, bytes: size, gap: "unreadable" };
    }
  }

  /** Whether the file at `rel` now differs from the copy in `entry`. */
  private async differs(dir: string, workdir: string, entry: Entry): Promise<boolean> {
    if (entry.gap) return true;
    const target = await insideFolder(workdir, entry.path);
    if (!target) return true;
    const now = await readFile(target.real).catch((error) => missing(error) ? null : Buffer.alloc(0));
    if (!entry.existed) return now !== null;
    if (now === null) return true;
    const before = await readFile(join(dir, entry.blob!)).catch(() => null);
    return !before || !before.equals(now);
  }

  async changes(conversationId: string, runId: string, workdir: string): Promise<TurnChanges> {
    const dir = this.dir(conversationId, runId);
    const index = await this.read(dir);
    if (!index) return { runId, files: [], commands: [], state: "none" };
    const files: TurnFile[] = await Promise.all(index.files.map(async (entry) => ({
      path: entry.path, existed: entry.existed, bytes: entry.bytes, changed: await this.differs(dir, workdir, entry),
      ...(entry.gap ? { gap: entry.gap } : {}),
    })));
    const state = index.after ? "put-back" : files.some((file) => file.changed && !file.gap) ? "changed" : "none";
    return { runId, files, commands: index.commands, state };
  }

  /** Restores each file to its copy from before the turn, keeping the turn's versions for `redo`. */
  putBack(conversationId: string, runId: string, workdir: string): Promise<PutBackResult> {
    const dir = this.dir(conversationId, runId);
    return this.serial(dir, async () => {
      const index = await this.read(dir);
      if (!index) throw new Error("This turn did not change any files.");
      if (index.after) throw new Error("These files are already put back.");
      const after: Entry[] = [];
      const plan: { entry: Entry; target: { real: string; rel: string } }[] = [];
      const result: PutBackResult = { restored: [], deleted: [], skipped: [] };
      for (const [n, entry] of index.files.entries()) {
        const target = entry.gap === "outside" ? null : await insideFolder(workdir, entry.path);
        if (entry.gap || !target) { result.skipped.push({ path: entry.path, reason: gapReason(entry.gap ?? "outside") }); continue; }
        // The turn's version first, so Undo can bring it back. It does not count against the run's cap.
        after.push(await this.copy(dir, `${n}.after`, target, index, false));
        plan.push({ entry, target });
      }
      await this.write(dir, { ...index, after });
      for (const { entry, target } of plan) {
        if (entry.existed) {
          await mkdir(dirname(target.real), { recursive: true });
          await writeFile(target.real, await readFile(join(dir, entry.blob!)));
          result.restored.push(entry.path);
        } else {
          await rm(target.real, { force: true });
          result.deleted.push(entry.path);
        }
      }
      return result;
    });
  }

  /** Brings back the versions the turn left, undoing `putBack`. */
  redo(conversationId: string, runId: string, workdir: string): Promise<PutBackResult> {
    const dir = this.dir(conversationId, runId);
    return this.serial(dir, async () => {
      const index = await this.read(dir);
      if (!index?.after) throw new Error("There is nothing to bring back.");
      const result: PutBackResult = { restored: [], deleted: [], skipped: [] };
      for (const entry of index.after) {
        const target = await insideFolder(workdir, entry.path);
        if (entry.gap || !target) { result.skipped.push({ path: entry.path, reason: gapReason(entry.gap ?? "outside") }); continue; }
        if (entry.existed) {
          await mkdir(dirname(target.real), { recursive: true });
          await writeFile(target.real, await readFile(join(dir, entry.blob!)));
          result.restored.push(entry.path);
        } else {
          await rm(target.real, { force: true });
          result.deleted.push(entry.path);
        }
      }
      await Promise.all(index.after.flatMap((entry) => entry.blob ? [rm(join(dir, entry.blob), { force: true })] : []));
      const { after: _after, ...rest } = index;
      await this.write(dir, rest);
      return result;
    });
  }

  /** Removes runs older than `maxAgeMs` and conversations left empty. */
  async prune(maxAgeMs = SNAPSHOT_MAX_AGE_MS): Promise<void> {
    const cutoff = this.now() - maxAgeMs;
    const conversations = await readdir(this.root).catch(() => [] as string[]);
    for (const conversation of conversations) {
      const folder = join(this.root, conversation);
      const runs = await readdir(folder).catch(() => [] as string[]);
      let left = runs.length;
      for (const run of runs) {
        const dir = join(folder, run);
        const index = await this.read(dir).catch(() => null);
        const created = index?.createdAt ?? (await stat(dir).catch(() => null))?.mtimeMs ?? 0;
        if (created < cutoff) { await rm(dir, { recursive: true, force: true }); left -= 1; }
      }
      if (left === 0) await rm(folder, { recursive: true, force: true });
    }
  }

  async forget(conversationId: string): Promise<void> {
    if (ID.test(conversationId)) await rm(join(this.root, conversationId), { recursive: true, force: true });
  }
}

function gapReason(gap: SnapshotGap): string {
  switch (gap) {
    case "too-large": return "Too large to keep a copy.";
    case "run-limit": return "This turn changed too much to keep a copy.";
    case "unreadable": return "No copy could be kept.";
    case "outside": return "Outside the chat's folder.";
  }
}

const id = (value: unknown) => {
  if (typeof value !== "string" || !ID.test(value)) throw new Error("Unknown turn.");
  return value;
};

/** File snapshots before writes, putting a turn's files back, and the activity panel (`ActivityApi` in crew-chat-activity-types.ts). */
export function activityPart(deps: ActivityDeps & ActivityHost): ChatPart {
  const store = new SnapshotStore(deps.root);
  const idle = (conversationId: string) => {
    if (deps.isWorking(conversationId)) throw new Error("Wait for the chat to finish before putting files back.");
  };
  return {
    handlers: {
      turnChanges: async (_ctx, conversationId, runId) => {
        const conversation = id(conversationId);
        return store.changes(conversation, id(runId), await deps.workingDirectory(conversation));
      },
      putBack: async (_ctx, conversationId, runId) => {
        const conversation = id(conversationId);
        idle(conversation);
        return store.putBack(conversation, id(runId), await deps.workingDirectory(conversation));
      },
      redoChanges: async (_ctx, conversationId, runId) => {
        const conversation = id(conversationId);
        idle(conversation);
        return store.redo(conversation, id(runId), await deps.workingDirectory(conversation));
      },
    },
    onReady() {
      deps.listen({
        beforeTool: async (conversationId, runId, request) => {
          if (!WRITING_TOOLS.has(request.tool) && request.tool !== "bash") return;
          await store.record(conversationId, runId, await deps.workingDirectory(conversationId), request);
        },
        deleted: (conversationId) => { void store.forget(conversationId).catch(() => {}); },
      });
      void store.prune().catch(() => {});
    },
  };
}
