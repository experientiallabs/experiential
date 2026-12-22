import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { open, readdir, readFile, stat, unlink } from "node:fs/promises";
import { join } from "node:path";
import { confined } from "./files-paths.js";
import { viewerFor } from "./files-preview.js";
import { writeTextAtomic } from "./knowledge-io.js";

/**
 * Earlier copies of text files, so the Files page can show what a run changed. A run reads its
 * folder's small text files when it starts (bounded per file and per run); a file it changed keeps
 * that copy in `<dataDir>/previous/`, at most `MAX_COPIES` copies in all, oldest dropped first.
 */

export const COPY_BYTES = 256 * 1024;
const RUN_BUDGET = 8 * 1024 * 1024;
export const MAX_COPIES = 300;
const TEXT_VIEWERS = new Set(["text", "markdown", "code", "html", "table"]);
const COPY_ID = /^[0-9a-f-]{36}$/;

/** Whether a file is text the changes view can compare. */
export const comparable = (path: string) => TEXT_VIEWERS.has(viewerFor(path));

/** Reads a small text file without following a link; null when it is large, binary or gone. */
export async function readSmallText(absolute: string): Promise<string | null> {
  let file;
  try { file = await open(absolute, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK); }
  catch { return null; }
  try {
    const info = await file.stat();
    if (!info.isFile() || info.size > COPY_BYTES) return null;
    const bytes = Buffer.alloc(info.size);
    const { bytesRead } = await file.read(bytes, 0, info.size, 0);
    const read = bytes.subarray(0, bytesRead);
    return read.includes(0) ? null : read.toString("utf8");
  } catch { return null; } finally { await file.close(); }
}

/** The text files of a folder as they are now, newest first, within the run's budget. */
export async function captureTexts(dir: string, paths: string[]): Promise<Map<string, string>> {
  const texts = new Map<string, string>();
  let budget = RUN_BUDGET;
  for (const path of paths) {
    if (!comparable(path)) continue;
    const text = await confined(dir, path).then(readSmallText, () => null);
    if (text === null || text.length > budget) continue;
    budget -= text.length;
    texts.set(path, text);
    if (budget <= 0) break;
  }
  return texts;
}

/** Keeps a copy; returns its id. Drops the oldest copies past the limit. */
export async function keepCopy(dataDir: string, text: string): Promise<string> {
  const id = randomUUID();
  const folder = join(dataDir, "previous");
  await writeTextAtomic(join(folder, `${id}.txt`), text);
  const names = (await readdir(folder)).filter((name) => name.endsWith(".txt"));
  if (names.length > MAX_COPIES) {
    const aged = await Promise.all(names.map(async (name) => ({ name, at: (await stat(join(folder, name)).catch(() => null))?.mtimeMs ?? 0 })));
    aged.sort((a, b) => a.at - b.at);
    for (const old of aged.slice(0, names.length - MAX_COPIES)) await unlink(join(folder, old.name)).catch(() => {});
  }
  return id;
}

/** A kept copy, or null when it was dropped. */
export async function readCopy(dataDir: string, id: string): Promise<string | null> {
  if (!COPY_ID.test(id)) return null;
  return readFile(join(dataDir, "previous", `${id}.txt`), "utf8").catch(() => null);
}

/**
 * An attachment's text as the person sent it, in `<dataDir>/originals/`: never pruned with the
 * earlier copies, so a comparison with what was sent stays possible; removed with its chat's folder.
 */
export async function keepOriginal(dataDir: string, text: string): Promise<string> {
  const id = randomUUID();
  await writeTextAtomic(join(dataDir, "originals", `${id}.txt`), text);
  return id;
}

export async function readOriginal(dataDir: string, id: string): Promise<string | null> {
  if (!COPY_ID.test(id)) return null;
  return readFile(join(dataDir, "originals", `${id}.txt`), "utf8").catch(() => null);
}

export async function dropOriginals(dataDir: string, ids: readonly string[]): Promise<void> {
  for (const id of ids) if (COPY_ID.test(id)) await unlink(join(dataDir, "originals", `${id}.txt`)).catch(() => {});
}
