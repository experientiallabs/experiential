import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { copyFile, lstat, mkdir, open, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { basename, extname, join } from "node:path";
import type { AttachmentRef } from "../../../crew-chat-types.js";
import { readBytes } from "../../storage.js";

/** Largest file one message can carry. */
export const ATTACHMENT_BYTES = 25 * 1024 * 1024;
/** Most files one message can carry. */
export const ATTACHMENTS_PER_MESSAGE = 20;
/** A paste this long, or with this many lines, becomes a file instead of message text. */
export const LONG_PASTE_CHARS = 900;
export const LONG_PASTE_LINES = 12;
/** Room for files attached to messages not sent yet. */
export const STAGING_BYTES = 1024 * 1024 * 1024;
/** Staged files nobody sent are removed after a day. */
const STALE_MS = 24 * 60 * 60 * 1000;
const STAGE_ID = /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/;

const TYPES: Record<string, string> = {
  ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp",
  ".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown", ".csv": "text/csv", ".tsv": "text/tab-separated-values",
  ".json": "application/json", ".html": "text/html", ".htm": "text/html", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".mp4": "video/mp4",
};
export function mimeTypeOf(name: string): string {
  return TYPES[extname(name).toLowerCase()] ?? "application/octet-stream";
}

/** A file name safe on every platform, keeping the extension. */
export function safeName(name: unknown): string {
  const raw = typeof name === "string" ? basename(name.replace(/\\/g, "/")) : "";
  const cleaned = raw.normalize("NFC").replace(/[\p{Cc}\p{Cf}<>:"/\\|?*]/gu, "_").replace(/^\.+/, "").trim().slice(-120);
  return cleaned || "file";
}

/** Where delivered attachments live in a conversation's folder: a private folder's, then a project folder's. */
const DELIVERED = ["attachments", join(".crew", "attachments")];

/** The files delivered into these conversation folders (regular files only, never through a link). */
export async function deliveredFiles(folders: readonly string[]): Promise<{ path: string; bytes: number }[]> {
  const found: { path: string; bytes: number }[] = [];
  for (const folder of new Set(folders)) {
    for (const sub of DELIVERED) {
      const dir = join(folder, sub);
      const own = await lstat(dir).catch(() => null);
      if (!own?.isDirectory()) continue;
      for (const name of await readdir(dir).catch(() => [] as string[])) {
        const info = await lstat(join(dir, name)).catch(() => null);
        if (info?.isFile()) found.push({ path: join(dir, name), bytes: info.size });
      }
    }
  }
  return found;
}

/** A picked path that is not a regular file. */
export class AttachRefused extends Error {
  constructor(readonly file: string, readonly why: "link" | "special") {
    super(why === "link" ? `${file} is a link to another file. Attach the file itself.` : `${file} is not a regular file.`);
  }
}

/** Files the user chose for their next message, kept privately until the message is sent. */
export class AttachmentStaging {
  constructor(private readonly root: string) {}

  private directory(id: string): string {
    if (typeof id !== "string" || !STAGE_ID.test(id)) throw new Error("This attachment is no longer available. Attach it again.");
    return join(this.root, id);
  }
  private async staged(id: string): Promise<{ path: string; name: string }> {
    const directory = this.directory(id);
    const [name] = await readdir(directory).catch(() => { throw new Error("This attachment is no longer available. Attach it again."); });
    if (!name) throw new Error("This attachment is no longer available. Attach it again.");
    return { path: join(directory, name), name };
  }

  private async ref(id: string, name: string, bytes: number, lines?: number, thumbnail?: string): Promise<AttachmentRef> {
    return { id, name, bytes, mimeType: mimeTypeOf(name), ...(lines === undefined ? {} : { lines }), ...(thumbnail ? { thumbnail } : {}) };
  }
  private async thumbnail(name: string, bytes: Uint8Array): Promise<string | undefined> {
    const type = mimeTypeOf(name);
    return type.startsWith("image/") && bytes.length <= 2 * 1024 * 1024 ? `data:${type};base64,${Buffer.from(bytes).toString("base64")}` : undefined;
  }

  /** Bytes the staged files take: files attached to messages not sent yet. */
  async used(): Promise<{ bytes: number; files: number }> {
    let bytes = 0, files = 0;
    for (const entry of await readdir(this.root).catch(() => [] as string[])) {
      if (!STAGE_ID.test(entry)) continue;
      for (const name of await readdir(join(this.root, entry)).catch(() => [] as string[])) {
        const info = await stat(join(this.root, entry, name)).catch(() => null);
        if (info?.isFile()) { bytes += info.size; files += 1; }
      }
    }
    return { bytes, files };
  }

  /** Removes staged files older than `minAgeMs` (files of a draft the user is writing now stay). */
  async clear(minAgeMs: number, now = Date.now()): Promise<void> {
    const entries = await readdir(this.root).catch(() => [] as string[]);
    await Promise.all(entries.filter((entry) => STAGE_ID.test(entry)).map(async (entry) => {
      const info = await stat(join(this.root, entry)).catch(() => null);
      if (info && now - info.mtimeMs >= minAgeMs) await rm(join(this.root, entry), { recursive: true, force: true });
    }));
  }

  async stageBytes(name: unknown, bytes: unknown): Promise<AttachmentRef> {
    if (!(bytes instanceof Uint8Array)) throw new Error("Couldn't read the dropped file. Try attaching it with the + button.");
    if (bytes.length > ATTACHMENT_BYTES) throw new Error("This file is larger than 25 MB.");
    if ((await this.used()).bytes + bytes.length > STAGING_BYTES) throw new Error("Attachment storage is full. Clear it in Settings, Chat.");
    const file = safeName(name);
    const id = randomUUID();
    await mkdir(join(this.root, id), { recursive: true, mode: 0o700 });
    await writeFile(join(this.root, id, file), bytes, { mode: 0o600, flag: "wx" });
    return this.ref(id, file, bytes.length, undefined, await this.thumbnail(file, bytes));
  }

  /**
   * Stages a file the user picked. Only a regular file is taken: a link (symlink) or a special file
   * (a pipe, a device, a socket) is refused, and the open does not follow a link swapped in after the check.
   */
  async stagePath(path: string): Promise<AttachmentRef> {
    const name = basename(path);
    const link = await lstat(path);
    if (link.isSymbolicLink()) throw new AttachRefused(name, "link");
    if (!link.isFile()) throw new AttachRefused(name, "special");
    if (link.size > ATTACHMENT_BYTES) throw new Error(`${name} is larger than 25 MB.`);
    const handle = await open(path, constants.O_RDONLY | constants.O_NONBLOCK | constants.O_NOFOLLOW);
    try {
      const info = await handle.stat();
      if (!info.isFile()) throw new AttachRefused(name, "special");
      if (info.size > ATTACHMENT_BYTES) throw new Error(`${name} is larger than 25 MB.`);
      return await this.stageBytes(name, await readBytes(handle, info.size));
    } finally { await handle.close(); }
  }

  /** Stages each picked file; the ones refused (links, special files, too large, unreadable) are named, not thrown. */
  async stagePaths(paths: readonly string[]): Promise<{ attached: AttachmentRef[]; refused: string[] }> {
    const attached: AttachmentRef[] = [];
    const refused: string[] = [];
    for (const path of paths.slice(0, ATTACHMENTS_PER_MESSAGE)) {
      try { attached.push(await this.stagePath(path)); } catch { refused.push(safeName(path)); }
    }
    return { attached, refused };
  }

  async stagePaste(text: unknown): Promise<AttachmentRef> {
    if (typeof text !== "string" || !text.trim()) throw new Error("Nothing to attach.");
    if (Buffer.byteLength(text) > ATTACHMENT_BYTES) throw new Error("This paste is larger than 25 MB.");
    const ref = await this.stageBytes(`pasted-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.txt`, Buffer.from(text, "utf8"));
    return { ...ref, lines: text.split("\n").length };
  }

  async readText(id: string): Promise<string> {
    const { path } = await this.staged(id);
    return readFile(path, "utf8");
  }

  async discard(id: string): Promise<void> {
    // Async so a bad id rejects (callers `.catch` it) rather than throwing synchronously.
    await rm(this.directory(id), { recursive: true, force: true });
  }

  /**
   * Copies staged files into the conversation's folder (`attachments/`, or `.crew/attachments/` in a
   * project folder) and returns their paths there. The caller discards the staged copies once the message is sent.
   */
  async deliver(refs: readonly AttachmentRef[], workspace: string, project: boolean): Promise<string[]> {
    if (refs.length > ATTACHMENTS_PER_MESSAGE) throw new Error(`Attach at most ${ATTACHMENTS_PER_MESSAGE} files to one message.`);
    const folder = project ? join(".crew", "attachments") : "attachments";
    await mkdir(join(workspace, folder), { recursive: true, mode: 0o700 });
    const taken = new Set(await readdir(join(workspace, folder)).catch(() => [] as string[]));
    const paths: string[] = [];
    for (const ref of refs) {
      const { path, name } = await this.staged(ref.id);
      const extension = extname(name);
      const stem = name.slice(0, name.length - extension.length);
      let target = name;
      for (let number = 2; taken.has(target); number += 1) target = `${stem} ${number}${extension}`;
      taken.add(target);
      await copyFile(path, join(workspace, folder, target), constants.COPYFILE_EXCL);
      paths.push(join(folder, target));
    }
    return paths;
  }

  /** Removes staged files older than a day (a message the user never sent). */
  async sweep(now = Date.now()): Promise<void> {
    const entries = await readdir(this.root).catch(() => [] as string[]);
    await Promise.all(entries.filter((entry) => STAGE_ID.test(entry)).map(async (entry) => {
      const info = await stat(join(this.root, entry)).catch(() => null);
      if (info && now - info.mtimeMs > STALE_MS) await rm(join(this.root, entry), { recursive: true, force: true });
    }));
  }
}
