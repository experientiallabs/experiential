import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { appendFile, open } from "node:fs/promises";
import { join } from "node:path";
import { SESSION_FILE } from "../../../../../src/runner/protocol.js";
import { readBytes } from "../../storage.js";

/**
 * The model's transcript of a conversation is Pi's session file: an append-only tree of entries
 * whose last line is where the next run continues ("the leaf"). Crew moves that point to edit a
 * message, switch branches or start fresh by appending one entry Pi keeps out of the model's
 * context. Entries are never rewritten or removed.
 */
export const BRANCH_MARKER = "exp-code-crew-branch";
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
      if (info.size > SESSION_BYTES) throw new Error("This conversation is too long to branch. Start a new one.");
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

/** Whether `id` is an entry of the transcript. */
export async function hasEntry(directory: string, id: string): Promise<boolean> {
  return (await readEntries(sessionPath(directory))).some((entry) => entry.id === id);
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
export async function continueFrom(directory: string, parent: string | null, summary?: string): Promise<string | null> {
  const path = sessionPath(directory);
  const { entries, torn } = await readSession(path);
  if (!entries.some((entry) => entry.type === "session")) {
    if (parent !== null) throw new Error("This conversation's model transcript is missing.");
    if (summary === undefined) return null;
  }
  const ids = new Set(entries.flatMap((entry) => typeof entry.id === "string" ? [entry.id] : []));
  if (parent !== null && !ids.has(parent)) throw new Error("This message is no longer in the model's transcript.");
  const timestamp = new Date().toISOString();
  const marker = { type: "custom", customType: BRANCH_MARKER, id: entryId(ids), parentId: parent, timestamp };
  ids.add(marker.id);
  const lines = [marker];
  // A summary is model context: Pi sends a custom message to the model as a user message.
  const note = summary === undefined ? null : { type: "custom_message", customType: BRANCH_MARKER, id: entryId(ids), parentId: marker.id, timestamp,
    content: `Summary of our conversation so far (older messages were condensed to save context):\n\n${summary}`, display: false };
  if (note) lines.push(note as typeof marker);
  if (!entries.length) throw new Error("This conversation's model transcript is missing.");
  // After a torn last line, start a new line so the marker is not glued to it (and lost).
  await appendFile(path, `${torn ? "\n" : ""}${lines.map((line) => JSON.stringify(line)).join("\n")}\n`, { mode: 0o600 });
  return note?.id ?? marker.id;
}

/**
 * The whole result of one tool call as the model received it (events carry only its tail): the text
 * parts of the session's tool result entry for `toolCallId`, newest first. Null when none is kept.
 */
export async function toolResultText(directory: string, toolCallId: string): Promise<string | null> {
  const entries = await readEntries(sessionPath(directory)) as (Entry & { message?: { role?: unknown; toolCallId?: unknown; content?: unknown } })[];
  const found = entries.findLast((entry) => entry.type === "message" && entry.message?.role === "toolResult" && entry.message.toolCallId === toolCallId);
  if (!found || !Array.isArray(found.message!.content)) return null;
  return (found.message!.content as { type?: unknown; text?: unknown }[]).flatMap((part) => part.type === "text" && typeof part.text === "string" ? [part.text] : []).join("\n");
}
