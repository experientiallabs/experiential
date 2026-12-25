/**
 * The Files routes of the fake cloud agents API (fake-cloud-agents.ts; docs/cloud-agents-api.md
 * "Files"): a per-agent in-memory workspace, the directory listing, the upload-for-download answer
 * and a fake storage route that serves the uploaded copy without a key, as a signed link does.
 *
 * The caller (the fake server) validates the path first (`validateFilePaths`, 422 invalid_path
 * before anything is asked), then checks the agent and wakes its container, then asks the "machine"
 * here (`listFiles` / `fileContent`), which answers outside_workspace, not_a_directory, not_a_file,
 * not_found and too_large.
 */

import { createHash, randomUUID } from "node:crypto";
import type { ServerResponse } from "node:http";

/** The contract's 25 MiB upload limit. */
export const FAKE_FILE_MAX_BYTES = 25 * 1024 * 1024;
export const FAKE_FILE_LIST_LIMIT = 500;
export const FAKE_FILE_LINK_MS = 5 * 60_000;
export const FAKE_STORAGE_PREFIX = "/storage/";

type Entry = { kind: "file"; bytes: Uint8Array; mtimeMs: number; size: number | null } | { kind: "dir"; mtimeMs: number };
type Answer = [number, unknown];

interface StoredCopy { agentId: string; bytes: Uint8Array; expired: boolean }

export interface FakeWorkspaceOptions {
  /** The largest file `/files/content` uploads (default 25 MiB): lower it to test too_large without the bytes. */
  maxBytes?: number;
}

export interface FakeWorkspace {
  /** Replaces the agent's workspace. Keys are relative `/`-separated paths; a key ending in "/" is an (empty) directory. */
  setFiles(agentId: string, files: Record<string, string | Uint8Array>, mtimeMs?: number): void;
  /** Reports `bytes` as the file's size (the machine's stat) without allocating them: over the limit is too_large. */
  setFileSize(agentId: string, path: string, bytes: number): void;
  /** These paths (and everything below them) resolve outside the workspace (a symlink out): 400 outside_workspace. */
  setOutsideWorkspace(agentId: string, paths: string[]): void;
  /** The next storage download of one of this agent's copies serves different bytes (its sha256 no longer matches). */
  corruptNextDownload(agentId: string): void;
  /** Every link handed out so far answers 403 from storage (past its `expiresAt`). */
  expireLinks(): void;
  /** Forgets an agent's workspace (its deletion). */
  drop(agentId: string): void;
  listFiles(agentId: string, query: Record<string, string>): Answer;
  fileContent(agentId: string, query: Record<string, string>, origin: string): Answer;
  /** Serves `GET /storage/<token>`; false when the path is not a storage path. */
  serveStorage(path: string, response: ServerResponse): boolean;
}

const refusal = (status: number, code: string, error: string): Answer => [status, { error, code }];

/**
 * The normalized relative path ("" is the workspace), or a 422 invalid_path answer: absolute, NUL,
 * over 1,024 characters, or a `..` that climbs out.
 */
export function normalizeFilePath(raw: string): string | Answer {
  if (raw.length > 1024) return refusal(422, "invalid_path", "path must be at most 1024 characters.");
  if (raw.includes("\0")) return refusal(422, "invalid_path", "path must not contain a NUL.");
  if (raw.startsWith("/") || raw.startsWith("\\") || /^[A-Za-z]:/.test(raw)) return refusal(422, "invalid_path", "path must be relative to the workspace.");
  const parts: string[] = [];
  for (const part of raw.split("/")) {
    if (part === "" || part === ".") continue;
    if (part === "..") {
      if (parts.length === 0) return refusal(422, "invalid_path", "path must stay inside the workspace.");
      parts.pop();
    } else parts.push(part);
  }
  return parts.join("/");
}

/** The 422 a file request answers before the machine is asked, or null when its paths are well formed. */
export function validateFilePaths(section: "files" | "content", query: Record<string, string>): Answer | null {
  if (section === "content") {
    if (query.path === undefined || query.path === "") return refusal(422, "invalid_path", "path is required.");
    const path = normalizeFilePath(query.path);
    if (typeof path !== "string") return path;
    if (path === "") return refusal(422, "invalid_path", "path must name a file.");
    return null;
  }
  if (query.recursive !== undefined && query.recursive !== "true" && query.recursive !== "false") {
    return [422, { detail: [{ loc: ["query", "recursive"], msg: "recursive must be true or false" }] }];
  }
  const dir = normalizeFilePath(query.dir ?? "");
  return typeof dir === "string" ? null : dir;
}

const CONTENT_TYPES: Record<string, string> = {
  md: "text/markdown", txt: "text/plain", png: "image/png", json: "application/json",
};

export function guessContentType(name: string): string {
  const dot = name.lastIndexOf(".");
  return (dot > 0 ? CONTENT_TYPES[name.slice(dot + 1).toLowerCase()] : undefined) ?? "application/octet-stream";
}

const parentOf = (path: string) => path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
const nameOf = (path: string) => path.slice(path.lastIndexOf("/") + 1);
const byName = (a: string, b: string) => { const x = nameOf(a); const y = nameOf(b); return x < y ? -1 : x > y ? 1 : 0; };
const SKIPPED_DIRS = new Set([".git", "node_modules"]);

export function createFakeWorkspace(options: FakeWorkspaceOptions = {}): FakeWorkspace {
  const maxBytes = options.maxBytes ?? FAKE_FILE_MAX_BYTES;
  const workspaces = new Map<string, Map<string, Entry>>();
  const outside = new Map<string, string[]>();
  const corrupt = new Set<string>();
  const copies = new Map<string, StoredCopy>();

  const workspace = (agentId: string): Map<string, Entry> => {
    let entries = workspaces.get(agentId);
    if (!entries) { entries = new Map([["", { kind: "dir", mtimeMs: Date.now() }]]); workspaces.set(agentId, entries); }
    return entries;
  };
  const isOutside = (agentId: string, path: string) =>
    (outside.get(agentId) ?? []).some((root) => path === root || path.startsWith(`${root}/`));
  const childrenOf = (entries: Map<string, Entry>, dir: string) =>
    [...entries.keys()].filter((path) => path !== "" && parentOf(path) === dir).sort(byName);
  const entryView = (path: string, entry: Entry) => entry.kind === "dir"
    ? { path, type: "dir", size: 4096, mtimeMs: entry.mtimeMs }
    : { path, type: "file", size: entry.size ?? entry.bytes.byteLength, mtimeMs: entry.mtimeMs };

  return {
    setFiles(agentId, files, mtimeMs = Date.now()) {
      const entries = new Map<string, Entry>([["", { kind: "dir", mtimeMs }]]);
      const addDirs = (path: string) => {
        for (let dir = path; dir !== ""; dir = parentOf(dir)) if (!entries.has(dir)) entries.set(dir, { kind: "dir", mtimeMs });
      };
      for (const [key, value] of Object.entries(files)) {
        const path = normalizeFilePath(key);
        if (typeof path !== "string" || path === "") throw new Error(`fake cloud agents: bad workspace path ${JSON.stringify(key)}`);
        if (key.endsWith("/")) { addDirs(path); continue; }
        addDirs(parentOf(path));
        const bytes = typeof value === "string" ? new TextEncoder().encode(value) : value;
        entries.set(path, { kind: "file", bytes, mtimeMs, size: null });
      }
      workspaces.set(agentId, entries);
    },
    setFileSize(agentId, path, bytes) {
      const entry = workspace(agentId).get(path);
      if (entry?.kind !== "file") throw new Error(`fake cloud agents: no file ${path} for agent ${agentId}`);
      entry.size = bytes;
    },
    setOutsideWorkspace(agentId, paths) { outside.set(agentId, [...paths]); },
    corruptNextDownload(agentId) { corrupt.add(agentId); },
    expireLinks() { for (const copy of copies.values()) copy.expired = true; },
    drop(agentId) { workspaces.delete(agentId); outside.delete(agentId); corrupt.delete(agentId); },

    listFiles(agentId, query) {
      const dir = normalizeFilePath(query.dir ?? "") as string;
      const recursive = query.recursive === "true";
      if (isOutside(agentId, dir)) return refusal(400, "outside_workspace", `${dir} is outside the workspace.`);
      const entries = workspace(agentId);
      const root = entries.get(dir);
      if (!root) return refusal(404, "not_found", `${dir} does not exist.`);
      if (root.kind !== "dir") return refusal(400, "not_a_directory", `${dir} is not a directory.`);
      const found: Record<string, unknown>[] = [];
      if (!recursive) {
        for (const path of childrenOf(entries, dir)) {
          found.push(entryView(path, entries.get(path)!));
          if (found.length > FAKE_FILE_LIST_LIMIT) break;
        }
      } else {
        const queue = [dir];
        while (queue.length > 0 && found.length <= FAKE_FILE_LIST_LIMIT) {
          const current = queue.shift()!;
          for (const path of childrenOf(entries, current)) {
            const entry = entries.get(path)!;
            if (entry.kind === "dir") { if (!SKIPPED_DIRS.has(nameOf(path))) queue.push(path); continue; }
            found.push(entryView(path, entry));
            if (found.length > FAKE_FILE_LIST_LIMIT) break;
          }
        }
      }
      return [200, { dir, recursive, entries: found.slice(0, FAKE_FILE_LIST_LIMIT), truncated: found.length > FAKE_FILE_LIST_LIMIT }];
    },

    fileContent(agentId, query, origin) {
      const path = normalizeFilePath(query.path ?? "") as string;
      if (isOutside(agentId, path)) return refusal(400, "outside_workspace", `${path} is outside the workspace.`);
      const entry = workspace(agentId).get(path);
      if (!entry) return refusal(404, "not_found", `${path} does not exist.`);
      if (entry.kind !== "file") return refusal(400, "not_a_file", `${path} is not a regular file.`);
      const size = entry.size ?? entry.bytes.byteLength;
      if (size > maxBytes) return refusal(413, "too_large", `${path} is larger than 25 MiB.`);
      const token = randomUUID();
      copies.set(token, { agentId, bytes: entry.bytes, expired: false });
      return [200, {
        path, name: nameOf(path), size, sha256: createHash("sha256").update(entry.bytes).digest("hex"),
        contentType: guessContentType(nameOf(path)), url: `${origin}${FAKE_STORAGE_PREFIX}${token}?token=${token}`,
        expiresAt: new Date(Date.now() + FAKE_FILE_LINK_MS).toISOString(),
      }];
    },

    serveStorage(path, response) {
      if (!path.startsWith(FAKE_STORAGE_PREFIX)) return false;
      const copy = copies.get(path.slice(FAKE_STORAGE_PREFIX.length));
      if (!copy || copy.expired) {
        response.writeHead(403, { "content-type": "application/json" });
        response.end(JSON.stringify({ statusCode: "403", error: "InvalidJWT", message: "jwt expired" }));
        return true;
      }
      let bytes = copy.bytes;
      if (corrupt.delete(copy.agentId)) {
        bytes = bytes.byteLength === 0 ? new Uint8Array([0]) : Uint8Array.from(bytes, (byte, index) => index === 0 ? byte ^ 0xff : byte);
      }
      response.writeHead(200, { "content-type": "application/octet-stream", "content-length": String(bytes.byteLength) });
      response.end(Buffer.from(bytes));
      return true;
    },
  };
}
