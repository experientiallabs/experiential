import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { mkdir, open, readFile, realpath, rename, stat, writeFile } from "node:fs/promises";
import { isAbsolute, join, relative, sep } from "node:path";
import { parseRunEvent } from "../../../src/runner/protocol.js";
import type { Conversation, FilePreview, Turn } from "../shared.js";

const ID = /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/;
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
export class ConversationStore {
  conversations: Conversation[] = [];
  private saving: Promise<void> = Promise.resolve();
  constructor(readonly root: string) {}
  directory(id: string): string { return join(this.root, checkedId(id)); }
  runDirectory(id: string, runId: string): string { return join(this.directory(id), "runs", checkedId(runId)); }
  async load(): Promise<void> {
    await mkdir(this.root, { recursive: true, mode: 0o700 });
    try {
      const data: unknown = JSON.parse(await readFile(join(this.root, "index.json"), "utf8"));
      if (!Array.isArray(data)) throw new Error("Invalid conversation index.");
      for (const item of data as Conversation[]) {
        checkedId(item.id);
        checkedText(item.workspace, 4096, "Workspace");
        checkedText(item.title, 200, "Title");
        if (!isAbsolute(item.workspace) || !Number.isFinite(item.updatedAt) || !Array.isArray(item.runs)) throw new Error("Invalid conversation index.");
        item.runs.forEach(checkedId);
      }
      this.conversations = data as Conversation[];
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
  }
  async save(): Promise<void> {
    this.saving = this.saving.catch(() => {}).then(() => writeJson(join(this.root, "index.json"), this.conversations));
    await this.saving;
  }
  get(id: string): Conversation {
    const found = this.conversations.find((item) => item.id === checkedId(id));
    if (!found) throw new Error("Conversation not found.");
    return found;
  }
  async create(workspace: string): Promise<Conversation> {
    const path = await realpath(workspace);
    if (!(await stat(path)).isDirectory()) throw new Error("Choose a folder.");
    const conversation = { id: randomUUID(), title: "New conversation", workspace: path, updatedAt: Date.now(), runs: [] };
    await mkdir(join(this.directory(conversation.id), "runs"), { recursive: true, mode: 0o700 });
    this.conversations.unshift(conversation);
    await this.save();
    return conversation;
  }
  async history(id: string): Promise<Turn[]> {
    return Promise.all(this.get(id).runs.map(async (runId, index) => {
      const path = join(this.runDirectory(id, runId), "events.jsonl");
      try {
        if ((await stat(path)).size > 32 * 1024 * 1024) throw new Error("This turn is too large to display. Its log is saved locally.");
        const text = await readFile(path, "utf8");
        return { id: runId, index, loadError: undefined, events: text.split("\n").flatMap((line) => { const event = parseRunEvent(line); return event ? [event] : []; }) };
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === "ENOENT") return { id: runId, index, loadError: undefined, events: [] };
        return { id: runId, index, events: [], loadError: (error as Error).message };
      }
    }));
  }
  async preview(id: string, name: string): Promise<FilePreview> {
    const path = await workspaceFile(this.get(id).workspace, name);
    const type = /\.(png|jpe?g|gif|webp)$/i.exec(path)?.[1]?.toLowerCase().replace("jpg", "jpeg");
    const limit = type ? 8 * 1024 * 1024 : 512 * 1024;
    const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
    try {
      const info = await file.stat();
      if (!info.isFile()) throw new Error("Choose a regular file.");
      if (info.size > limit) throw new Error("This file is too large to preview. Use Show in folder.");
      const buffer = Buffer.alloc(limit + 1);
      const { bytesRead } = await file.read(buffer, 0, buffer.length, 0);
      if (bytesRead > limit) throw new Error("This file is too large to preview. Use Show in folder.");
      const bytes = buffer.subarray(0, bytesRead);
      if (type) return { path: name, image: `data:image/${type};base64,${bytes.toString("base64")}`, truncated: false };
      if (bytes.includes(0)) throw new Error("This file needs another app. Use Show in folder.");
      return { path: name, text: bytes.toString("utf8"), truncated: false };
    } finally { await file.close(); }
  }
}
