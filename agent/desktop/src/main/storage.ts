import { createHash, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { lstat, mkdir, open, readFile, readdir, realpath, rename, rm, stat, writeFile, type FileHandle } from "node:fs/promises";
import { tmpdir } from "node:os";
import { isAbsolute, join, relative, sep } from "node:path";
import { parseRunEvent, SESSION_FILE } from "../../../src/runner/protocol.js";
import { sidebarOrder } from "../conversation-order.js";
import { readApprovalRecords } from "./approval-records.js";
import { CONNECTOR_ID, MAX_CHAT_CONNECTORS, type ConnectorSelection, type Conversation, type DropEdge, type FilePreview, type OpenedProject, type Turn } from "../shared.js";

const ID = /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/;
const HISTORY_BYTES = 32 * 1024 * 1024;
const HISTORY_EVENTS = 20_000;
const HISTORY_LIMIT = "Older history exceeds the display limit. Its logs are saved locally.";
const TITLE_LIMIT = 200;
const FORK_TITLE = /^(.+) \((\d+)\)$/su;

function nextForkTitle(source: Conversation, conversations: Conversation[]): string {
  const base = FORK_TITLE.exec(source.title)?.[1] ?? source.title;
  let highest = 0n;
  for (const thread of conversations) {
    if (source.temporary ? !thread.temporary : thread.temporary || thread.workspace !== source.workspace) continue;
    const match = FORK_TITLE.exec(thread.title);
    if (!match) continue;
    const digits = match[2]!;
    if (match[1] !== base.slice(0, TITLE_LIMIT - digits.length - 3).trimEnd()) continue;
    const version = BigInt(digits);
    if (version > highest) highest = version;
  }
  const suffix = ` (${highest + 1n})`;
  return base.slice(0, TITLE_LIMIT - suffix.length).trimEnd() + suffix;
}

/** A short read is not EOF, including on network and FUSE filesystems. */
export async function readBytes(file: { read(buffer: Buffer, offset: number, length: number, position: null): Promise<{ bytesRead: number }> }, capacity: number): Promise<Buffer> {
  const buffer = Buffer.alloc(capacity);
  let length = 0;
  while (length < buffer.length) {
    const { bytesRead } = await file.read(buffer, length, buffer.length - length, null);
    if (!bytesRead) break;
    length += bytesRead;
  }
  return buffer.subarray(0, length);
}

/** Replace Pi's session identity while preserving the entry format and its branch graph. */
async function writeForkHeader(source: FileHandle, size: number, output: FileHandle, path: string, fork: Conversation): Promise<number> {
  const parts: Buffer[] = [];
  let offset = 0;
  while (offset < size) {
    const buffer = Buffer.allocUnsafe(Math.min(8192, size - offset));
    const { bytesRead } = await source.read(buffer, 0, buffer.length, offset);
    if (!bytesRead) break;
    const chunk = buffer.subarray(0, bytesRead);
    const newline = chunk.indexOf(10);
    parts.push(newline < 0 ? chunk : chunk.subarray(0, newline));
    offset += newline < 0 ? bytesRead : newline + 1;
    if (newline < 0 && offset < size) continue;
    const line = Buffer.concat(parts).toString("utf8").trim();
    parts.length = 0;
    if (!line) continue;
    const header: unknown = JSON.parse(line);
    if (!header || typeof header !== "object" || !("type" in header) || header.type !== "session" || !("id" in header) || typeof header.id !== "string") break;
    await output.writeFile(`${JSON.stringify({ ...header, id: fork.id, cwd: fork.workspace, timestamp: new Date(fork.updatedAt).toISOString(), parentSession: path })}\n`);
    return offset;
  }
  throw new Error("The saved model context has an invalid session header.");
}

/** Copy a saved log without following links or buffering a whole conversation. */
async function copyHistoryFile(sourcePath: string, destinationPath: string, fork?: Conversation): Promise<boolean> {
  const source = await open(sourcePath, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = await source.stat();
    if (!info.isFile()) throw new Error("This conversation history is not a regular file.");
    if (fork && info.size === 0) return false;
    const output = await open(destinationPath, "wx", 0o600);
    try {
      let offset = fork ? await writeForkHeader(source, info.size, output, sourcePath, fork) : 0;
      if (offset < info.size) {
        for await (const chunk of source.createReadStream({ start: offset, end: info.size - 1 })) {
          await output.writeFile(chunk);
          offset += chunk.length;
        }
        if (offset !== info.size) throw new Error("The conversation changed while its history was being copied. Try again.");
      }
    } finally { await output.close(); }
    return true;
  } finally { await source.close(); }
}

async function checkHistoryDirectory(path: string): Promise<void> {
  if (!(await lstat(path)).isDirectory()) throw new Error("The conversation's saved history directory is unavailable.");
}

export function checkedId(value: unknown): string {
  if (typeof value !== "string" || !ID.test(value)) throw new Error("Unknown conversation or turn.");
  return value;
}
export function checkedText(value: unknown, limit: number, label: string): string {
  if (typeof value !== "string" || !value.trim() || value.length > limit || value.includes("\0")) {
    throw new Error(`${label} must contain between 1 and ${limit.toLocaleString()} characters.`);
  }
  return value;
}
export async function writeJson(path: string, value: unknown): Promise<void> {
  const temporary = `${path}.${randomUUID()}.tmp`;
  await writeFile(temporary, `${JSON.stringify(value)}\n`, { mode: 0o600 });
  await rename(temporary, path);
}
/** Resolve both sides before checking containment, including symlink targets. */
export async function workspaceFile(workspace: string, value: unknown): Promise<string> {
  const name = checkedText(value, 4096, "File path");
  if (isAbsolute(name)) throw new Error("Choose a file inside this workspace.");
  const root = await realpath(workspace);
  const path = await realpath(join(root, name));
  const rel = relative(root, path);
  if (!rel || rel === ".." || rel.startsWith(`..${sep}`) || isAbsolute(rel)) throw new Error("Choose a file inside this workspace.");
  if (!(await stat(path)).isFile()) throw new Error("Choose a regular file.");
  return path;
}
async function projectDirectory(workspace: string): Promise<string> {
  const path = await realpath(workspace);
  if (!(await stat(path)).isDirectory()) throw new Error("Choose a project folder.");
  return path;
}
/** Removes delivered attachment copies (`attachments/<name>` or `.crew/attachments/<name>`) from a working folder: regular files only, never through a link. */
export async function removeAttachments(workspace: string, paths: readonly string[]): Promise<void> {
  for (const path of new Set(paths)) {
    const parts = typeof path === "string" ? path.split(/[\\/]+/) : [];
    const folder = parts.length === 2 && parts[0] === "attachments" ? ["attachments"] : parts.length === 3 && parts[0] === ".crew" && parts[1] === "attachments" ? [".crew", "attachments"] : null;
    const name = parts.at(-1);
    if (!folder || !name || name === "." || name === "..") continue;
    let dir = workspace;
    let safe = true;
    for (const part of folder) { dir = join(dir, part); if (!(await lstat(dir).catch(() => null))?.isDirectory()) { safe = false; break; } }
    if (!safe) continue;
    const file = join(dir, name);
    if ((await lstat(file).catch(() => null))?.isFile()) await rm(file, { force: true });
  }
}

export class ConversationStore {
  conversations: Conversation[] = [];
  private openedProjects: string[] = [];
  get projects(): string[] {
    return [...new Set([...this.openedProjects, ...this.conversations.filter((thread) => !thread.temporary).map((thread) => thread.workspace)])];
  }
  get savedConversations(): Conversation[] {
    return this.conversations.filter((thread) => thread.runs.length > 0 || thread.archived || thread.forkedFrom).sort((a, b) => b.updatedAt - a.updatedAt);
  }
  private saving: Promise<void> = Promise.resolve();
  private opening: Promise<unknown> = Promise.resolve();
  constructor(readonly root: string, private readonly tempBase = tmpdir()) {}

  /** The temp namespace belongs to this desktop profile. Never take a cleanup path from the renderer or index. */
  private async temporaryRoot(): Promise<string> {
    const profile = createHash("sha256").update(await realpath(this.root)).digest("hex").slice(0, 24);
    return join(await realpath(this.tempBase), `exp-code-${profile}`);
  }
  private async privateDirectory(path: string): Promise<void> {
    await mkdir(path, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== "EEXIST") throw error;
    });
    const info = await lstat(path);
    if (!info.isDirectory() || info.uid !== process.getuid?.() || (info.mode & 0o077) !== 0) {
      throw new Error("The temporary chat directory must be a private directory owned by your account.");
    }
  }
  private async temporaryWorkspace(id: string): Promise<string> {
    const root = await this.temporaryRoot();
    await this.privateDirectory(root);
    const path = join(root, checkedId(id));
    await this.privateDirectory(path);
    return path;
  }
  /** Recreate a cleared temporary folder on demand. History stays in the conversation directory. */
  async workingDirectory(id: string): Promise<string> {
    const thread = this.get(id);
    return thread.temporary ? this.temporaryWorkspace(id) : thread.workspace;
  }
  private async removeData(directory: string, id: string): Promise<void> {
    const temporary = await lstat(join(directory, "temporary")).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== "ENOENT") throw error;
      return undefined;
    });
    if (temporary?.isFile()) {
      const root = await this.temporaryRoot();
      // A purged temp root needs no cleanup. Reject a replacement symlink or a foreign root.
      const info = await lstat(root).catch((error: NodeJS.ErrnoException) => {
        if (error.code !== "ENOENT") throw error;
        return undefined;
      });
      if (info?.isDirectory() && info.uid === process.getuid?.() && (info.mode & 0o077) === 0) {
        await rm(join(root, checkedId(id)), { recursive: true, force: true, maxRetries: 3 });
      }
    }
    await rm(directory, { recursive: true, force: true, maxRetries: 3 });
  }
  directory(id: string): string { return join(this.root, checkedId(id)); }
  runDirectory(id: string, runId: string): string { return join(this.directory(id), "runs", checkedId(runId)); }
  async load(): Promise<void> {
    await mkdir(this.root, { recursive: true, mode: 0o700 });
    try {
      const data: unknown = JSON.parse(await readFile(join(this.root, "index.json"), "utf8"));
      if (!Array.isArray(data)) throw new Error("Invalid conversation index.");
      let scratchRoot: string | undefined;
      for (const item of data as Conversation[]) {
        checkedId(item.id);
        checkedText(item.workspace, 4096, "Workspace");
        checkedText(item.title, TITLE_LIMIT, "Title");
        if (!isAbsolute(item.workspace) || !Number.isFinite(item.updatedAt) || !Array.isArray(item.runs)) throw new Error("Invalid conversation index.");
        item.runs.forEach(checkedId);
        if (item.connectors !== undefined && (!Array.isArray(item.connectors) || item.connectors.length > MAX_CHAT_CONNECTORS ||
          item.connectors.some(choice => !choice || typeof choice.id !== "string" || !CONNECTOR_ID.test(choice.id) || typeof choice.connectionId !== "string" || !ID.test(choice.connectionId)) ||
          new Set(item.connectors.map(choice => `${choice.id}/${choice.connectionId}`)).size !== item.connectors.length)) throw new Error("Invalid conversation connectors.");
        if (item.sidebarPosition !== undefined && (!Number.isSafeInteger(item.sidebarPosition) || item.sidebarPosition < 0)) throw new Error("Invalid conversation position.");
        if (item.forkedFrom !== undefined) {
          checkedId(item.forkedFrom?.id);
          const count = item.forkedFrom.runCount;
          if (!Number.isSafeInteger(count) || count < 0 || count > item.runs.length) throw new Error("Invalid fork history.");
        }
        if (item.temporary !== undefined && item.temporary !== true) throw new Error("Invalid temporary chat state.");
        if (item.temporary) item.workspace = join(scratchRoot ??= await this.temporaryRoot(), item.id);
        if (item.archived !== undefined && typeof item.archived !== "boolean") throw new Error("Invalid archive state.");
      }
      this.conversations = data as Conversation[];
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
    let folders: string[] = [];
    try {
      const saved: unknown = JSON.parse(await readFile(join(this.root, "projects.json"), "utf8"));
      if (!Array.isArray(saved) || !saved.every((path) => typeof path === "string" && isAbsolute(path))) {
        throw new Error("Invalid project folder list.");
      }
      folders = saved;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
    this.openedProjects = folders;
    // A staged directory is restored if the app stopped before committing the index.
    for (const name of await readdir(this.root)) {
      if (name.startsWith(".forking-")) {
        const id = name.slice(".forking-".length);
        if (ID.test(id)) {
          if (!this.conversations.some((item) => item.id === id)) await this.removeData(this.directory(id), id);
          await rm(join(this.root, name), { force: true });
        }
        continue;
      }
      if (!name.startsWith(".deleting-")) continue;
      const id = name.slice(".deleting-".length);
      if (!ID.test(id)) continue;
      const staged = join(this.root, name);
      if (this.conversations.some((item) => item.id === id)) await rename(staged, this.directory(id));
      else await this.removeData(staged, id);
    }
  }
  private commit<T>(write: () => Promise<T>): Promise<T> {
    const result = this.saving.then(write);
    this.saving = result.then(() => {}, () => {});
    return result;
  }
  save(added?: Conversation): Promise<void> {
    return this.commit(async () => {
      if (added?.forkedFrom) added.title = nextForkTitle(this.get(added.forkedFrom.id), this.conversations);
      await writeJson(join(this.root, "index.json"), added ? [added, ...this.conversations] : this.conversations);
      if (added) this.conversations.unshift(added);
    });
  }
  /**
   * Points a conversation at a project folder, or back at its private folder (null). The private
   * folder's files stay where they are and are removed with the conversation, as before.
   */
  setWorkspace(id: string, project: string | null): Promise<Conversation> {
    return this.commit(async () => {
      const thread = this.get(id);
      if (thread.archived) throw new Error("Restore this chat to change its folder.");
      if (project === null) {
        const marker = join(this.directory(thread.id), "temporary");
        await writeFile(marker, "", { mode: 0o600, flag: "a" });
        thread.workspace = await this.temporaryWorkspace(thread.id);
        thread.temporary = true;
      } else {
        const path = await projectDirectory(checkedText(project, 4096, "Folder"));
        const scratch = await this.temporaryRoot();
        if (path === scratch || path.startsWith(scratch + sep)) throw new Error("Choose a folder outside the temporary chat folder.");
        thread.workspace = path;
        delete thread.temporary;
      }
      await writeJson(join(this.root, "index.json"), this.conversations);
      return thread;
    });
  }
  moveConversation(id: string, targetId: string, edge: DropEdge): Promise<string[]> {
    return this.commit(async () => {
      const source = this.get(id);
      const target = this.get(targetId);
      if (source.temporary || target.temporary || source.workspace !== target.workspace || source.archived || target.archived) {
        throw new Error("Choose two visible conversations in the same project.");
      }
      if (edge !== "before" && edge !== "after") throw new Error("Choose a position above or below the conversation.");
      const project = this.savedConversations.filter((thread) => !thread.temporary && thread.workspace === source.workspace);
      const all = sidebarOrder(project);
      const visible = sidebarOrder(project.filter((thread) => !thread.archived)).map((thread) => thread.id);
      if (!visible.includes(id) || !visible.includes(targetId)) throw new Error("Only saved conversations can be reordered.");
      if (id === targetId) throw new Error("Choose a different conversation to move beside.");
      visible.splice(visible.indexOf(id), 1);
      visible.splice(visible.indexOf(targetId) + (edge === "after" ? 1 : 0), 0, id);
      // Keep hidden conversations in their slots, including when their parent is archived.
      let next = 0;
      const order = all.map((thread) => thread.archived ? thread.id : visible[next++]!);
      const positions = new Map(order.map((threadId, position) => [threadId, position]));
      await writeJson(join(this.root, "index.json"), this.conversations.map((thread) =>
        positions.has(thread.id) ? { ...thread, sidebarPosition: positions.get(thread.id) } : thread));
      for (const thread of project) thread.sidebarPosition = positions.get(thread.id)!;
      return order;
    });
  }
  get(id: string): Conversation {
    const found = this.conversations.find((item) => item.id === checkedId(id));
    if (!found) throw new Error("Conversation not found.");
    return found;
  }
  /** Opening a folder again selects its latest thread. Only the native picker registers folders. */
  openProject(workspace: string): Promise<OpenedProject> {
    const result = this.opening.then(async () => {
      const path = await projectDirectory(workspace);
      if (this.conversations.some((thread) => thread.temporary && (path === thread.workspace || path.startsWith(thread.workspace + sep)))) {
        throw new Error("Choose a project outside the temporary chat folder.");
      }
      if (!this.openedProjects.includes(path)) {
        const projects = [...this.openedProjects, path];
        await writeJson(join(this.root, "projects.json"), projects);
        this.openedProjects = projects;
      }
      const latest = this.savedConversations.find((thread) => thread.workspace === path && !thread.temporary && !thread.archived);
      return { workspace: path, latest: latest ?? null };
    });
    this.opening = result.catch(() => {});
    return result;
  }
  async newConversation(project?: string, connectors: ConnectorSelection[] = []): Promise<Conversation> {
    if (project === undefined) return this.createInDirectory(undefined, connectors);
    if (!this.projects.includes(project)) throw new Error("Open this project folder first.");
    const path = await projectDirectory(project);
    if (path !== project) throw new Error("This project folder moved. Open it again.");
    return this.createInDirectory(path, connectors);
  }
  async create(workspace?: string): Promise<Conversation> {
    return this.createInDirectory(workspace === undefined ? undefined : await projectDirectory(workspace));
  }
  async forkConversation(id: string, connectors: ConnectorSelection[] = []): Promise<Conversation> {
    const source = this.get(id);
    if (source.archived) throw new Error("Restore the conversation before forking it.");
    return this.createInDirectory(source.temporary ? undefined : source.workspace, connectors, source);
  }
  private async copyForkHistory(source: Conversation, fork: Conversation): Promise<void> {
    const from = this.directory(source.id);
    await checkHistoryDirectory(from);
    let hasTranscript = false;
    try {
      hasTranscript = await copyHistoryFile(join(from, SESSION_FILE), join(this.directory(fork.id), SESSION_FILE), fork);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
    if (!hasTranscript && source.runs.length) {
      // A run can stop before Pi saves its first model response.
      const interruptedBeforeReply = (await this.history(source.id)).every(({ events }) =>
        events.some((event) => event.type === "run_end" && event.status !== "complete" && event.turns === 0)
        && !events.some((event) => event.type === "text" || event.type === "thinking" || event.type === "tool_start"));
      if (!interruptedBeforeReply) throw new Error("This conversation's saved model context is missing.");
    }
    await checkHistoryDirectory(join(from, "runs"));
    for (const run of fork.runs) {
      const sourceRun = this.runDirectory(source.id, run);
      await checkHistoryDirectory(sourceRun);
      const destinationRun = this.runDirectory(fork.id, run);
      await mkdir(destinationRun, { mode: 0o700 });
      await copyHistoryFile(join(sourceRun, "events.jsonl"), join(destinationRun, "events.jsonl"));
      // A retried turn keeps naming the turn it answered again (`rerun.json`), so the fork shows no second copy of its message.
      await copyHistoryFile(join(sourceRun, "rerun.json"), join(destinationRun, "rerun.json")).catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; });
    }
  }
  private async createInDirectory(workspace?: string, connectors: ConnectorSelection[] = [], source?: Conversation): Promise<Conversation> {
    const id = randomUUID();
    const directory = this.directory(id);
    const pending = source ? join(this.root, `.forking-${id}`) : undefined;
    let path = workspace;
    let allocated = false;
    await mkdir(this.root, { recursive: true, mode: 0o700 });
    if (pending) await writeFile(pending, "", { flag: "wx", mode: 0o600 });
    try {
      await mkdir(directory, { mode: 0o700 });
      allocated = true;
      await mkdir(join(directory, "runs"), { mode: 0o700 });
      if (path === undefined) {
        await writeFile(join(directory, "temporary"), "", { mode: 0o600, flag: "wx" });
        path = await this.temporaryWorkspace(id);
      }
      const conversation: Conversation = { id, title: "New conversation", workspace: path, updatedAt: Date.now(), runs: source ? [...source.runs] : [], connectors,
        ...(source ? { forkedFrom: { id: source.id, runCount: source.runs.length } } : {}),
        ...(workspace === undefined ? { temporary: true } : {}) };
      if (source) await this.copyForkHistory(source, conversation);
      await this.save(conversation);
      // The index commits the fork. Startup also clears markers left after that point.
      if (pending) await rm(pending, { force: true }).catch(() => {});
      return conversation;
    } catch (error) {
      if (allocated) await this.removeData(directory, id);
      if (pending) await rm(pending, { force: true });
      throw error;
    }
  }
  setConnectors(id: string, connectors: ConnectorSelection[]): Promise<Conversation> {
    return this.commit(async () => {
      const thread = this.get(id);
      const updated = { ...thread, connectors };
      const index = this.conversations.map(item => item.id === id ? updated : item);
      await writeJson(join(this.root, "index.json"), index);
      this.conversations = index;
      return updated;
    });
  }
  async setArchived(id: string, archived: boolean): Promise<void> {
    if (typeof archived !== "boolean") throw new Error("Invalid archive state.");
    const thread = this.get(id);
    const previous = thread.archived;
    thread.archived = archived;
    try { await this.save(); }
    catch (error) { thread.archived = previous; throw error; }
  }
  async deleteConversation(id: string): Promise<void> {
    const thread = this.get(id);
    // The files attached to its messages go with it (copies in its working folder; the bot's own files stay).
    const attached = thread.temporary ? [] : await this.history(id).then((turns) => turns.flatMap((turn) => turn.events.flatMap((event) =>
      event.type === "run_start" && Array.isArray(event.attachments) ? event.attachments : [])), () => [] as string[]);
    const directory = this.directory(id);
    const staged = join(this.root, `.deleting-${id}`);
    await rename(directory, staged);
    this.conversations = this.conversations.filter((item) => item.id !== id);
    try { await this.save(); }
    catch (error) {
      this.conversations.push(thread);
      await rename(staged, directory);
      throw error;
    }
    await removeAttachments(thread.workspace, attached).catch(() => {});
    try { await this.removeData(staged, id); }
    catch { throw new Error("Conversation removed from the list. Reopen Exp Desktop to finish deleting its local files."); }
  }
  async history(id: string): Promise<Turn[]> {
    const runs = [...this.get(id).runs];
    const turns: Turn[] = [];
    let bytesRemaining = HISTORY_BYTES;
    let eventsRemaining = HISTORY_EVENTS;
    // Prefer recent work, bound the entire response, and keep omitted turns in their saved positions.
    for (let index = runs.length - 1; index >= 0; index -= 1) {
      const runId = runs[index]!;
      const path = join(this.runDirectory(id, runId), "events.jsonl");
      try {
        if (bytesRemaining <= 0 || eventsRemaining <= 0) throw new Error(HISTORY_LIMIT);
        const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
        let text: string;
        let byteCount: number;
        try {
          const info = await file.stat();
          if (!info.isFile()) throw new Error("This turn's log is not a regular file.");
          if (info.size > HISTORY_BYTES) throw new Error("This turn is too large to display. Its log is saved locally.");
          if (info.size > bytesRemaining) throw new Error(HISTORY_LIMIT);
          // Read only this snapshot, even if the runner appends more while it is open.
          const buffer = await readBytes(file, info.size);
          byteCount = buffer.length;
          text = buffer.toString("utf8");
        } finally { await file.close(); }
        const events: Turn["events"] = [];
        for (const line of text.matchAll(/[^\n]+/g)) {
          const event = parseRunEvent(line[0]);
          if (!event) continue;
          if (events.length >= eventsRemaining) throw new Error(HISTORY_LIMIT);
          events.push(event);
        }
        // Charge only retained turns, so an omitted large turn cannot hide smaller ones.
        bytesRemaining -= byteCount;
        eventsRemaining -= events.length;
        // A retried turn names the failed one it answers again (written by the service, `rerun.json`).
        const retryOf = await readFile(join(this.runDirectory(id, runId), "rerun.json"), "utf8")
          .then((text) => (JSON.parse(text) as { retryOf?: unknown }).retryOf, () => null);
        const approvals = await readApprovalRecords(this.runDirectory(id, runId));
        turns.push({ id: runId, index, events, ...typeof retryOf === "string" ? { retryOf } : {}, ...approvals.length ? { approvals } : {} });
      } catch (error) {
        turns.push({ id: runId, index, events: [], loadError: (error as NodeJS.ErrnoException).code === "ENOENT" ? undefined : (error as Error).message });
      }
    }
    return turns.reverse();
  }
  async preview(id: string, name: string): Promise<FilePreview> {
    const path = await workspaceFile(await this.workingDirectory(id), name);
    const type = /\.(png|jpe?g|gif|webp)$/i.exec(path)?.[1]?.toLowerCase().replace("jpg", "jpeg");
    // A table reads up to 25 MB, so the pane can parse it and say which of its own limits it passes.
    const limit = type ? 8 * 1024 * 1024 : /\.(csv|tsv)$/i.test(path) ? 25 * 1024 * 1024 : 512 * 1024;
    const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
    try {
      const info = await file.stat();
      if (!info.isFile()) throw new Error("Choose a regular file.");
      if (info.size > limit) throw new Error("This file is too large to preview. Use Show in folder.");
      const bytes = await readBytes(file, limit + 1);
      if (bytes.length > limit) throw new Error("This file is too large to preview. Use Show in folder.");
      if (type) return { path: name, image: `data:image/${type};base64,${bytes.toString("base64")}`, truncated: false };
      if (bytes.includes(0)) throw new Error("This file needs another app. Use Show in folder.");
      return { path: name, text: bytes.toString("utf8"), truncated: false };
    } finally { await file.close(); }
  }
}
