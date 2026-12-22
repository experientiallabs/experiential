import { constants } from "node:fs";
import { lstat, open, readdir, realpath } from "node:fs/promises";
import { join, relative, sep } from "node:path";
import { ControlError } from "./control.js";
import { conversationOf, describe, number, resolveTarget, type ControlDeps, type ControlMethods } from "./control-target.js";

/** Bounds of `exp-code crew results`: how many files, how many bytes, and how much one read returns. */
export const DEFAULT_MAX_FILES = 200;
export const MAX_FILES = 5000;
export const DEFAULT_MAX_BYTES = 500 * 1024 * 1024;
export const MAX_BYTES = 4 * 1024 * 1024 * 1024;
export const CHUNK_BYTES = 1024 * 1024;
const MAX_DEPTH = 12;

export interface ResultFile { path: string; size: number }

/**
 * The regular files under a working folder, newest last, within the limits. Links, devices and
 * anything past the depth limit are left out; `skipped` says how many files the limits dropped.
 */
export async function listResults(root: string, maxFiles: number, maxBytes: number, under = ""): Promise<{ files: ResultFile[]; skipped: number; bytes: number }> {
  const files: (ResultFile & { mtime: number })[] = [];
  let skipped = 0;
  async function walk(folder: string, depth: number): Promise<void> {
    if (depth > MAX_DEPTH) return;
    for (const entry of (await readdir(folder, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
      const path = join(folder, entry.name);
      if (entry.isDirectory()) await walk(path, depth + 1);
      else if (entry.isFile()) {
        const info = await lstat(path);
        files.push({ path: relative(root, path).split(sep).join("/"), size: info.size, mtime: info.mtimeMs });
      }
    }
  }
  await walk(under ? join(root, ...under.split("/")) : root, 0);
  const kept: ResultFile[] = [];
  let bytes = 0;
  for (const file of files.sort((a, b) => a.path.localeCompare(b.path))) {
    if (kept.length >= maxFiles || bytes + file.size > maxBytes) { skipped += 1; continue; }
    kept.push({ path: file.path, size: file.size });
    bytes += file.size;
  }
  return { files: kept, skipped, bytes };
}

/** Reads part of one listed file, refusing anything outside the folder or behind a link. */
export async function readResultChunk(root: string, path: unknown, offset: unknown): Promise<{ data: string; size: number; done: boolean }> {
  if (typeof path !== "string" || !path || path.includes("\0") || path.split("/").some((part) => part === ".." || part === "")) throw new ControlError("invalid", "Name a file the results list gave.");
  const start = typeof offset === "number" && Number.isSafeInteger(offset) && offset >= 0 ? offset : 0;
  const base = await realpath(root);
  const full = join(base, ...path.split("/"));
  if (await realpath(full).catch(() => "") !== full) throw new ControlError("invalid", "This file is a link or no longer exists.");
  const file = await open(full, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = await file.stat();
    if (!info.isFile()) throw new ControlError("invalid", "This is not a regular file.");
    const length = Math.max(0, Math.min(CHUNK_BYTES, info.size - start));
    const buffer = Buffer.alloc(length);
    const { bytesRead } = length ? await file.read(buffer, 0, length, start) : { bytesRead: 0 };
    return { data: buffer.subarray(0, bytesRead).toString("base64"), size: info.size, done: start + bytesRead >= info.size };
  } finally { await file.close(); }
}

/**
 * `results` lists what a bot or channel produced: its transcript and the files in its working
 * folder, within file and byte limits. `resultFile` streams one file in 1 MB parts. The client
 * writes them where it chooses; the app never writes outside its own data.
 */
export function resultsMethods(deps: ControlDeps): ControlMethods {
  const { ctx } = deps;
  return {
    results: { access: "read", async run(params) {
      const record = resolveTarget(ctx.roster(), params.target, params.kind);
      const maxFiles = number(params.maxFiles, DEFAULT_MAX_FILES, MAX_FILES, "The file limit");
      const maxBytes = number(params.maxBytes, DEFAULT_MAX_BYTES, MAX_BYTES, "The byte limit");
      const folder = await ctx.app.workingDirectory(conversationOf(record));
      // GP-41: --root names one folder inside the working folder; paths stay relative to the working folder.
      const root = params.root === undefined ? "" : typeof params.root === "string" && params.root && !params.root.includes("\0") && !params.root.split("/").some((part) => part === ".." || part === "")
        ? params.root.replace(/\/+$/, "") : (() => { throw new ControlError("invalid", "The root is a folder inside the working folder, like reports or out/site."); })();
      if (root) {
        const base = await realpath(folder);
        const inside = await realpath(join(base, ...root.split("/"))).catch(() => "");
        if (inside !== join(base, ...root.split("/")) || !(await lstat(inside)).isDirectory()) throw new ControlError("not_found", `There is no folder ${root} in the working folder.`);
      }
      const listed = await listResults(folder, maxFiles, maxBytes, root);
      const { markdown } = await deps.transcript(record.kind === "bot" ? { kind: "bot", id: record.bot.id } : { kind: "channel", id: record.channel.id });
      return { target: describe(record), transcript: markdown, ...listed };
    } },
    resultFile: { access: "read", async run(params) {
      const record = resolveTarget(ctx.roster(), params.target, params.kind);
      return readResultChunk(await ctx.app.workingDirectory(conversationOf(record)), params.path, params.offset);
    } },
  };
}
