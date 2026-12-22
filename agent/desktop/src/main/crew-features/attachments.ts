import { lstat, readdir, realpath, stat } from "node:fs/promises";
import { extname, isAbsolute, join, relative } from "node:path";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/**
 * The files a bot's reply names, as the chat shows them under the reply: pictures, clips,
 * other files and folders of that chat's own folder. A path resolves only inside the folder of
 * the conversation the reply belongs to, through no link (symlink) and to no special file; anything else is left out, never read.
 */
export type AttachmentKind = "image" | "video" | "audio" | "file" | "folder";

export interface Attachment {
  /** The path as the folder knows it, relative and with forward slashes. */
  path: string;
  kind: AttachmentKind;
  /** Bytes, for files. */
  size?: number;
  /** A folder's first entries (names; folders end in "/"). */
  entries?: string[];
  /** True when the folder has more entries than `entries` lists. */
  more?: boolean;
}

/** What the renderer calls (`crewFeature<AttachmentsApi>("attachments")`). */
export interface AttachmentsApi {
  /** The named paths that exist in the conversation's folder, in the order given, each once. */
  describe(conversationId: string, paths: string[]): Promise<Attachment[]>;
  /** Opens a file or folder of the conversation's folder in its default app ("Open original"). */
  open(conversationId: string, path: string): Promise<void>;
}

export const ATTACHMENT_LIMITS = { paths: 24, entries: 12 } as const;
const IMAGE = new Set([".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".avif"]);
const VIDEO = new Set([".mp4", ".webm", ".mov", ".m4v"]);
const AUDIO = new Set([".mp3", ".wav", ".m4a", ".ogg", ".oga", ".flac", ".aac"]);

/** A file's kind by its extension. */
export function kindOf(path: string): Exclude<AttachmentKind, "folder"> {
  const extension = extname(path).toLowerCase();
  return IMAGE.has(extension) ? "image" : VIDEO.has(extension) ? "video" : AUDIO.has(extension) ? "audio" : "file";
}

/**
 * `value` inside `root`, or null when it is outside, hidden, missing, reached through a link
 * (symlink) at any step, or not a regular file or folder (a pipe, device or socket).
 */
export async function resolveInside(root: string, value: string): Promise<{ absolute: string; path: string } | null> {
  const name = value.trim().replace(/^\.\//, "").replace(/\/+$/, "");
  if (!name || name.length > 4096) return null;
  try {
    const base = await realpath(root);
    let rel = name;
    if (isAbsolute(name)) {
      const inBase = relative(base, name);
      const inRoot = relative(root, name);
      rel = [inBase, inRoot].find((candidate) => candidate && !candidate.startsWith("..") && !isAbsolute(candidate)) ?? "..";
    }
    const parts = rel.split(/[\\/]+/).filter((part) => part && part !== ".");
    if (parts.length === 0 || parts.some((part) => part === ".." || part.startsWith("."))) return null;
    let absolute = base;
    for (const [index, part] of parts.entries()) {
      absolute = join(absolute, part);
      const info = await lstat(absolute);
      if (info.isSymbolicLink()) return null;
      const last = index === parts.length - 1;
      if (last ? !info.isFile() && !info.isDirectory() : !info.isDirectory()) return null;
    }
    return { absolute, path: parts.join("/") };
  } catch { return null; }
}

async function folderOf(ctx: CrewFeatureContext, conversationId: unknown): Promise<string> {
  if (typeof conversationId !== "string" || !ctx.chatFor(conversationId)) throw new Error("That chat no longer exists.");
  return ctx.workingDirectory(conversationId);
}

/** Describes the paths that exist inside `root`. */
export async function describeIn(root: string, paths: readonly unknown[]): Promise<Attachment[]> {
  const found: Attachment[] = [];
  const seen = new Set<string>();
  for (const value of paths.slice(0, ATTACHMENT_LIMITS.paths)) {
    if (typeof value !== "string") continue;
    const resolved = await resolveInside(root, value);
    if (!resolved || seen.has(resolved.path)) continue;
    seen.add(resolved.path);
    const info = await stat(resolved.absolute).catch(() => null);
    if (info?.isFile()) found.push({ path: resolved.path, kind: kindOf(resolved.path), size: info.size });
    else if (info?.isDirectory()) {
      const all = (await readdir(resolved.absolute, { withFileTypes: true }).catch(() => []))
        .filter((entry) => !entry.name.startsWith(".")).map((entry) => entry.isDirectory() ? `${entry.name}/` : entry.name).sort((a, b) => a.localeCompare(b));
      found.push({ path: resolved.path, kind: "folder", entries: all.slice(0, ATTACHMENT_LIMITS.entries), more: all.length > ATTACHMENT_LIMITS.entries });
    }
  }
  return found;
}

export const attachments = defineCrewFeature<AttachmentsApi>({
  id: "attachments",
  title: "Attachments",
  handlers: {
    describe: async (ctx, conversationId, paths) => describeIn(await folderOf(ctx, conversationId), Array.isArray(paths) ? paths : []),
    open: async (ctx, conversationId, path) => {
      const resolved = typeof path === "string" ? await resolveInside(await folderOf(ctx, conversationId), path) : null;
      if (!resolved) throw new Error("That file is no longer in this chat's folder.");
      await ctx.app.openPath(resolved.absolute);
    },
  },
});
