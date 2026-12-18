import { createHash, randomBytes } from "node:crypto";
import { mkdir, open, readFile, rename, rm, writeFile } from "node:fs/promises";
import { constants } from "node:fs";
import { dirname, join, posix } from "node:path";
import type { CrewChat } from "../../shared.js";
import { workspaceFile } from "../storage.js";

/**
 * Saved local apps: an HTML page a bot wrote, copied with the files it links to into the app's own
 * folder, one folder per version. A later change of the page by the bot adds a version; the app
 * shows the newest one unless the user keeps an older one.
 */

/** One snapshot of the page and the files it links to. */
export interface LocalAppVersion {
  n: number;
  createdAt: number;
  /** Covers every file's path and bytes: an unchanged page makes no new version. */
  hash: string;
  /** Workspace-relative paths, the page first. */
  files: string[];
  bytes: number;
}

export interface LocalApp {
  id: string;
  name: string;
  chat: CrewChat;
  conversationId: string;
  /** The bot or channel's name and color when the app was saved, for when it is gone. */
  chatName: string;
  chatColor?: string;
  /** The page, relative to the chat's folder. */
  source: string;
  createdAt: number;
  updatedAt: number;
  versions: LocalAppVersion[];
  /** A version the user chose to keep showing; `null` follows the newest. */
  kept: number | null;
}

interface AppsFile { version: 1; apps: LocalApp[] }

const MAX_FILES = 40;
const MAX_FILE_BYTES = 10 * 1024 * 1024;
const MAX_TOTAL_BYTES = 25 * 1024 * 1024;
const MAX_VERSIONS = 30;
const MAX_NAME = 80;
export const APP_ID = /^[0-9a-f]{16}$/;

const isHtml = (path: string) => /\.html?$/i.test(path);

/** A display name from a page's title, else its file name. */
export function appNameOf(html: string, path: string): string {
  const title = /<title[^>]*>([^<]{1,200})<\/title>/i.exec(html)?.[1]?.replace(/\s+/g, " ").trim();
  const base = posix.basename(path).replace(/\.html?$/i, "");
  const folder = posix.dirname(path);
  const name = title || (base === "index" && folder !== "." ? posix.basename(folder) : base) || "App";
  return name.slice(0, MAX_NAME);
}

export function checkedAppName(value: unknown): string {
  const name = typeof value === "string" ? value.replace(/[\p{Cc}\p{Cf}]/gu, " ").replace(/\s+/g, " ").trim() : "";
  if (!name) throw new Error("Give the app a name.");
  if (name.length > MAX_NAME) throw new Error(`Keep the name under ${MAX_NAME} characters.`);
  return name;
}

/** A relative path a page links to, inside the chat's folder, or null for links that leave it. */
export function linkedPath(from: string, ref: string): string | null {
  const clean = ref.trim().split(/[?#]/)[0]!;
  if (!clean || /^[a-z][a-z0-9+.-]*:/i.test(clean) || clean.startsWith("/") || clean.startsWith("\\")) return null;
  let decoded: string;
  try { decoded = decodeURIComponent(clean); } catch { return null; }
  const joined = posix.normalize(posix.join(posix.dirname(from), decoded));
  return joined.startsWith("../") || joined === ".." || joined === "." ? null : joined;
}

/** Relative links of a page (`src`, `href`) or a style sheet (`url()`, `@import`). */
export function linksOf(path: string, text: string): string[] {
  const refs = isHtml(path)
    ? [...text.matchAll(/\s(?:src|href)\s*=\s*(?:"([^"]*)"|'([^']*)')/gi)].map((match) => match[1] ?? match[2] ?? "")
    : /\.css$/i.test(path) ? [...text.matchAll(/url\(\s*["']?([^"')]+)["']?\s*\)|@import\s+["']([^"']+)["']/gi)].map((match) => match[1] ?? match[2] ?? "") : [];
  return [...new Set(refs.flatMap((ref) => linkedPath(path, ref) ?? []))];
}

async function readWorkspaceBytes(workspace: string, path: string, limit: number): Promise<Buffer> {
  const real = await workspaceFile(workspace, path);
  const file = await open(real, constants.O_RDONLY | constants.O_NOFOLLOW);
  try {
    const info = await file.stat();
    if (!info.isFile()) throw new Error(`${path} is not a file.`);
    if (info.size > limit) throw new Error(`${path} is larger than ${Math.round(limit / 1024 / 1024)} MB.`);
    return await file.readFile();
  } finally { await file.close(); }
}

/** The page and every file it links to that exists in the folder, within the size limits. */
export async function collectAppFiles(workspace: string, entry: string): Promise<Map<string, Buffer>> {
  if (!isHtml(entry)) throw new Error("Choose an .html file to save as an app.");
  const files = new Map<string, Buffer>();
  files.set(entry, await readWorkspaceBytes(workspace, entry, MAX_FILE_BYTES));
  let total = files.get(entry)!.length;
  const queue = linksOf(entry, files.get(entry)!.toString("utf8"));
  while (queue.length && files.size < MAX_FILES) {
    const path = queue.shift()!;
    if (files.has(path)) continue;
    // A link to a file that is not there (or leaves the folder through a symlink) is left out.
    const bytes = await readWorkspaceBytes(workspace, path, MAX_FILE_BYTES).catch(() => null);
    if (!bytes || total + bytes.length > MAX_TOTAL_BYTES) continue;
    files.set(path, bytes);
    total += bytes.length;
    if (/\.css$/i.test(path)) queue.push(...linksOf(path, bytes.toString("utf8")));
  }
  return files;
}

export function hashFiles(files: Map<string, Buffer>): string {
  const hash = createHash("sha256");
  for (const [path, bytes] of [...files].sort(([a], [b]) => a.localeCompare(b))) hash.update(path).update("\0").update(createHash("sha256").update(bytes).digest()).update("\0");
  return hash.digest("hex");
}

/** Writes files below `folder` by their relative paths. */
export async function writeFiles(folder: string, files: Map<string, Buffer>): Promise<void> {
  for (const [path, bytes] of files) {
    const target = join(folder, ...path.split("/"));
    await mkdir(dirname(target), { recursive: true, mode: 0o700 });
    await writeFile(target, bytes, { mode: 0o600 });
  }
}

export interface LocalAppStoreOptions {
  /** `<feature data>`: `apps.json` and `apps/<id>/v<n>/`. */
  root: string;
  /** The chat's folder for a conversation. */
  workspace(conversationId: string): string;
  now?: () => number;
}

/** The saved apps and their versions. Changes are serialized; the list is written atomically. */
export class LocalAppStore {
  private apps: LocalApp[] | null = null;
  private queue: Promise<unknown> = Promise.resolve();
  constructor(private readonly options: LocalAppStoreOptions) {}

  private now() { return this.options.now?.() ?? Date.now(); }
  private get listFile() { return join(this.options.root, "apps.json"); }
  versionFolder(id: string, n: number): string {
    if (!APP_ID.test(id) || !Number.isInteger(n) || n < 1) throw new Error("This app version does not exist.");
    return join(this.options.root, "apps", id, `v${n}`);
  }

  private async load(): Promise<LocalApp[]> {
    if (this.apps) return this.apps;
    try {
      const saved = JSON.parse(await readFile(this.listFile, "utf8")) as AppsFile;
      if (saved?.version !== 1 || !Array.isArray(saved.apps)) throw new Error("The saved apps list has an unknown format.");
      this.apps = saved.apps;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      this.apps = [];
    }
    return this.apps;
  }
  private async persist(apps: LocalApp[]): Promise<void> {
    await mkdir(this.options.root, { recursive: true, mode: 0o700 });
    const temp = `${this.listFile}.${randomBytes(4).toString("hex")}.tmp`;
    await writeFile(temp, JSON.stringify({ version: 1, apps } satisfies AppsFile, null, 2), { mode: 0o600 });
    await rename(temp, this.listFile);
    this.apps = apps;
  }
  private serial<T>(action: () => Promise<T>): Promise<T> {
    const next = this.queue.then(action, action);
    this.queue = next.catch(() => {});
    return next;
  }

  async list(): Promise<LocalApp[]> { return structuredClone(await this.load()); }
  async get(id: unknown): Promise<LocalApp> {
    const app = (await this.load()).find((entry) => entry.id === id);
    if (!app) throw new Error("This app was removed.");
    return structuredClone(app);
  }

  /** The version the app shows: the kept one, else the newest. */
  static shown(app: LocalApp): LocalAppVersion {
    return app.versions.find((version) => version.n === app.kept) ?? app.versions.at(-1)!;
  }

  /**
   * Saves a page as an app. Saving the same page of the same chat again returns that app, with a new
   * version when the page changed.
   */
  save(input: { chat: CrewChat; conversationId: string; chatName: string; chatColor?: string; source: string; name?: string }): Promise<LocalApp> {
    return this.serial(async () => {
      const apps = await this.load();
      const existing = apps.find((app) => app.conversationId === input.conversationId && app.source === input.source);
      if (existing) {
        await this.snapshotLocked(existing.id);
        return structuredClone(this.apps!.find((app) => app.id === existing.id)!);
      }
      const files = await collectAppFiles(this.options.workspace(input.conversationId), input.source);
      const id = randomBytes(8).toString("hex");
      const now = this.now();
      const version: LocalAppVersion = { n: 1, createdAt: now, hash: hashFiles(files), files: [...files.keys()], bytes: [...files.values()].reduce((sum, bytes) => sum + bytes.length, 0) };
      await writeFiles(this.versionFolder(id, 1), files);
      const app: LocalApp = { id, name: input.name ? checkedAppName(input.name) : appNameOf(files.get(input.source)!.toString("utf8"), input.source),
        chat: input.chat, conversationId: input.conversationId, chatName: input.chatName, ...(input.chatColor ? { chatColor: input.chatColor } : {}),
        source: input.source, createdAt: now, updatedAt: now, versions: [version], kept: null };
      await this.persist([...apps, app]);
      return structuredClone(app);
    });
  }

  /** Copies the page again; returns true when it changed and became a new version. */
  snapshot(id: string): Promise<boolean> { return this.serial(() => this.snapshotLocked(id)); }
  private async snapshotLocked(id: string): Promise<boolean> {
    const apps = await this.load();
    const app = apps.find((entry) => entry.id === id);
    if (!app) throw new Error("This app was removed.");
    const files = await collectAppFiles(this.options.workspace(app.conversationId), app.source);
    const hash = hashFiles(files);
    if (app.versions.at(-1)?.hash === hash) return false;
    const n = (app.versions.at(-1)?.n ?? 0) + 1;
    await writeFiles(this.versionFolder(id, n), files);
    const version: LocalAppVersion = { n, createdAt: this.now(), hash, files: [...files.keys()], bytes: [...files.values()].reduce((sum, bytes) => sum + bytes.length, 0) };
    let versions = [...app.versions, version];
    // Old versions go first, never the kept one.
    const dropped: number[] = [];
    while (versions.length > MAX_VERSIONS) {
      const old = versions.find((entry) => entry.n !== app.kept)!;
      dropped.push(old.n);
      versions = versions.filter((entry) => entry !== old);
    }
    await this.persist(apps.map((entry) => entry.id === id ? { ...entry, versions, updatedAt: version.createdAt } : entry));
    for (const n of dropped) await rm(this.versionFolder(id, n), { recursive: true, force: true });
    return true;
  }

  /** Snapshots every app of a conversation; returns the ids that got a new version. */
  async refreshConversation(conversationId: string): Promise<string[]> {
    const changed: string[] = [];
    for (const app of (await this.load()).filter((entry) => entry.conversationId === conversationId)) {
      // A page the bot deleted or moved keeps the versions already saved.
      if (await this.snapshot(app.id).catch(() => false)) changed.push(app.id);
    }
    return changed;
  }

  private update(id: unknown, change: (app: LocalApp) => LocalApp): Promise<LocalApp> {
    return this.serial(async () => {
      const apps = await this.load();
      const app = apps.find((entry) => entry.id === id);
      if (!app) throw new Error("This app was removed.");
      const next = change(app);
      await this.persist(apps.map((entry) => entry.id === id ? next : entry));
      return structuredClone(next);
    });
  }
  rename(id: unknown, name: unknown): Promise<LocalApp> {
    const checked = checkedAppName(name);
    return this.update(id, (app) => ({ ...app, name: checked }));
  }
  keep(id: unknown, n: unknown): Promise<LocalApp> {
    return this.update(id, (app) => {
      if (n === null) return { ...app, kept: null };
      if (!app.versions.some((version) => version.n === n)) throw new Error("This version is no longer kept. Choose another.");
      return { ...app, kept: n as number };
    });
  }
  remove(id: unknown): Promise<void> {
    return this.serial(async () => {
      const apps = await this.load();
      if (!apps.some((entry) => entry.id === id)) return;
      await this.persist(apps.filter((entry) => entry.id !== id));
      await rm(join(this.options.root, "apps", id as string), { recursive: true, force: true });
    });
  }
}
