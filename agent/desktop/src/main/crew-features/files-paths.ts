import { lstat, readdir, realpath } from "node:fs/promises";
import { isAbsolute, join, relative, sep } from "node:path";

/**
 * Paths inside one folder: relative names checked before they touch the disk, symlinks refused,
 * and bounded recursive listings (regular files only, links never followed, hidden names skipped).
 */

export const MAX_DEPTH = 8;
export const MAX_FILES = 2000;
const SKIPPED = new Set(["node_modules", "__pycache__"]);
const BAD_NAME = /[\u0000-\u001f<>:"|?*\\]/;

/**
 * A relative path inside a folder, as forward-slash segments. Refuses absolute paths, `..`, hidden
 * segments, control characters and names Windows cannot hold. "" (or ".") is the folder itself.
 */
export function cleanRelative(value: unknown, label = "Path"): string {
  if (typeof value !== "string" || value.length > 1024) throw new Error(`${label} is not valid.`);
  const trimmed = value.trim().replace(/^\.\/+/, "");
  if (trimmed === "" || trimmed === ".") return "";
  if (isAbsolute(trimmed) || /^[A-Za-z]:/.test(trimmed) || trimmed.startsWith("/")) throw new Error(`${label} must be inside the folder.`);
  const parts = trimmed.split("/").filter((part) => part !== "" && part !== ".");
  for (const part of parts) {
    if (part === "..") throw new Error(`${label} must be inside the folder.`);
    if (part.startsWith(".") || BAD_NAME.test(part) || part.length > 255 || /[. ]$/.test(part)) throw new Error(`"${part}" is not a usable name.`);
  }
  return parts.join("/");
}

/** One file or folder name (no slashes), for New folder and Rename. */
export function cleanName(value: unknown): string {
  if (typeof value !== "string") throw new Error("Type a name.");
  const name = value.trim();
  if (!name) throw new Error("Type a name.");
  if (name.includes("/")) throw new Error("A name cannot contain a slash.");
  return cleanRelative(name, "Name");
}

/**
 * The absolute path of `relativePath` under `root`, after checking that no existing segment is a
 * symlink and that the resolved path stays inside the folder. Missing trailing segments are allowed
 * (for a file about to be written).
 */
export async function confined(root: string, relativePath: string): Promise<string> {
  const base = await realpath(root);
  let current = base;
  for (const part of relativePath ? relativePath.split("/") : []) {
    current = join(current, part);
    let info;
    try { info = await lstat(current); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") continue;
      throw error;
    }
    if (info.isSymbolicLink()) throw new Error("Links are not followed here.");
  }
  const rel = relative(base, current);
  if (rel === ".." || rel.startsWith(`..${sep}`) || isAbsolute(rel)) throw new Error("Choose a file inside the folder.");
  return current;
}

export interface WalkedFile { path: string; size: number; modified: number }
export interface Walk { files: WalkedFile[]; folders: string[]; truncated: boolean }

/** Every regular file below `root`, newest first, within the depth and count limits. */
export async function walk(root: string, limit = MAX_FILES): Promise<Walk> {
  const files: WalkedFile[] = [];
  const folders: string[] = [];
  let truncated = false;
  async function visit(directory: string, prefix: string, depth: number): Promise<void> {
    if (depth > MAX_DEPTH) { truncated = true; return; }
    let entries;
    try { entries = await readdir(directory, { withFileTypes: true }); }
    catch { return; }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      if (files.length >= limit) { truncated = true; return; }
      if (entry.name.startsWith(".") || SKIPPED.has(entry.name) || entry.isSymbolicLink()) continue;
      const path = prefix ? `${prefix}/${entry.name}` : entry.name;
      const absolute = join(directory, entry.name);
      if (entry.isDirectory()) {
        folders.push(path);
        await visit(absolute, path, depth + 1);
      } else if (entry.isFile()) {
        try {
          const info = await lstat(absolute);
          if (info.isFile()) files.push({ path, size: info.size, modified: info.mtimeMs });
        } catch { /* Removed while listing. */ }
      }
    }
  }
  await visit(root, "", 0);
  files.sort((a, b) => b.modified - a.modified || a.path.localeCompare(b.path));
  return { files, folders, truncated };
}

/** A folder's files as `path -> "mtime:size"`, to tell what a run changed. */
export async function snapshot(root: string): Promise<Map<string, string>> {
  const { files } = await walk(root);
  return new Map(files.map((file) => [file.path, `${file.modified}:${file.size}`]));
}

/** What changed between two snapshots: created and changed files, and deleted ones. */
export function diffSnapshots(before: Map<string, string>, after: Map<string, string>): { created: string[]; changed: string[]; deleted: string[] } {
  const created: string[] = [], changed: string[] = [], deleted: string[] = [];
  for (const [path, stamp] of after) {
    const previous = before.get(path);
    if (previous === undefined) created.push(path);
    else if (previous !== stamp) changed.push(path);
  }
  // A truncated listing could miss a file that still exists, so deletions only count below the limit.
  if (before.size < MAX_FILES && after.size < MAX_FILES) for (const path of before.keys()) if (!after.has(path)) deleted.push(path);
  return { created, changed, deleted };
}
