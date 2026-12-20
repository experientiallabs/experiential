import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { appendFile, open } from "node:fs/promises";
import { join } from "node:path";
import { SESSION_FILE } from "../../../src/runner/protocol.js";
import { readBytes } from "./storage.js";

/**
 * The model's transcript of a conversation is Pi's session file: an append-only tree of entries
 * whose last line is where the next run continues ("the leaf"). Retry moves that point back to
 * before the failed turn by appending one entry Pi keeps out of the model's context. Entries are
 * never rewritten or removed.
 */
export const REWIND_MARKER = "exp-code-rewind";
const SESSION_BYTES = 64 * 1024 * 1024;

interface Entry { type?: unknown; id?: unknown; parentId?: unknown }

export function sessionPath(directory: string): string {
  return join(directory, SESSION_FILE);
}

async function readEntries(path: string): Promise<Entry[]> {
  return (await readSession(path)).entries;
}

/** The entries, and whether the file ends mid-line (a runner that stopped while writing). */
async function readSession(path: string): Promise<{ entries: Entry[]; torn: boolean }> {
  let text: string;
  try {
    const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
    try {
      const info = await file.stat();
      if (!info.isFile()) throw new Error("The conversation's model transcript is not a regular file.");
      if (info.size > SESSION_BYTES) throw new Error("This conversation is too long to rewind. Start a new one.");
      text = (await readBytes(file, info.size)).toString("utf8");
    } finally { await file.close(); }
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return { entries: [], torn: false };
    throw error;
  }
  const entries: Entry[] = [];
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    try { entries.push(JSON.parse(line) as Entry); } catch { /* A torn last line is the runner's to finish. */ }
  }
  return { entries, torn: text.length > 0 && !text.endsWith("\n") };
}

/** The id of the entry the next run continues from, or null when the transcript is empty. */
export async function sessionLeaf(directory: string): Promise<string | null> {
  const entries = await readEntries(sessionPath(directory));
  const last = entries.findLast((entry) => entry.type !== "session" && typeof entry.id === "string");
  return typeof last?.id === "string" ? last.id : null;
}

function entryId(existing: Set<string>): string {
  for (;;) {
    const id = randomUUID().slice(0, 8);
    if (!existing.has(id)) return id;
  }
}

/**
 * Makes the next run continue from `parent` (an entry id, or null for an empty context). Nothing
 * is written when the transcript does not exist yet and the next run starts from nothing anyway.
 * Returns the marker's id.
 */
export async function continueFrom(directory: string, parent: string | null): Promise<string | null> {
  const path = sessionPath(directory);
  const { entries, torn } = await readSession(path);
  if (!entries.some((entry) => entry.type === "session")) {
    if (parent !== null) throw new Error("This conversation's model transcript is missing.");
    return null;
  }
  const ids = new Set(entries.flatMap((entry) => typeof entry.id === "string" ? [entry.id] : []));
  if (parent !== null && !ids.has(parent)) throw new Error("This message is no longer in the model's transcript.");
  const marker = { type: "custom", customType: REWIND_MARKER, id: entryId(ids), parentId: parent, timestamp: new Date().toISOString() };
  // After a torn last line, start a new line so the marker is not glued to it (and lost).
  await appendFile(path, `${torn ? "\n" : ""}${JSON.stringify(marker)}\n`, { mode: 0o600 });
  return marker.id;
}
