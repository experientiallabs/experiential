import { randomUUID } from "node:crypto";
import { lstat, mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { ConnectorSession } from "./connector-tools.js";

/**
 * Tool results too long for the model: the model gets the first part and an id, and the whole
 * result is kept in the conversation's own folder (`tool-results/`), read back a page at a time
 * with `tool_result_read`. Only that conversation's runs can read it; a sweep removes results a
 * day old.
 */

export const TOOL_RESULTS_FOLDER = "tool-results";
/** Characters `tool_result_read` returns per call. */
export const RESULT_PAGE = 16_000;
/** A kept result is removed this long after it was saved. */
export const RESULT_KEPT_MS = 24 * 60 * 60 * 1000;
const RESULT_ID = /^r-[a-f0-9]{12}$/;

/** Saves `text` under the conversation folder `dir` and returns its id. */
export async function spillResult(dir: string, text: string): Promise<string> {
  const folder = join(dir, TOOL_RESULTS_FOLDER);
  await mkdir(folder, { recursive: true, mode: 0o700 });
  const id = `r-${randomUUID().replace(/-/g, "").slice(0, 12)}`;
  await writeFile(join(folder, `${id}.txt`), text, { mode: 0o600, flag: "wx" });
  return id;
}

/** The notice under a trimmed result: its size, what was shown, and how to read on. */
export function spilledNotice(id: string, total: number, shown: number): string {
  return `[This result has ${total.toLocaleString("en-US")} characters; the first ${shown.toLocaleString("en-US")} are above. Call tool_result_read with id "${id}" and offset ${shown} for the rest.]`;
}

/** A page of a kept result, with where the next page starts. */
export async function readSpilled(dir: string, id: unknown, offset: unknown): Promise<string> {
  if (typeof id !== "string" || !RESULT_ID.test(id)) throw new Error("Give the id from the trimmed result's notice.");
  const start = typeof offset === "number" && Number.isInteger(offset) && offset >= 0 ? offset : 0;
  const text = await readFile(join(dir, TOOL_RESULTS_FOLDER, `${id}.txt`), "utf8").catch(() => null);
  if (text === null) throw new Error("That result is no longer kept (results are kept for a day, in the conversation that made them). Run the tool again.");
  if (start >= text.length) return `[Nothing after offset ${start}: the result has ${text.length.toLocaleString("en-US")} characters.]`;
  const end = Math.min(text.length, start + RESULT_PAGE);
  const page = text.slice(start, end);
  return end < text.length ? `${page}\n[Characters ${start} to ${end} of ${text.length}. Next: offset ${end}.]` : `${page}\n[End of the result.]`;
}

/** The `tool_result_read` tool of one conversation's runs, as a session of host tools. */
export function toolResultsSession(dir: string): ConnectorSession {
  return {
    tools: [{
      name: "tool_result_read",
      description: `Read more of a tool result that was too long and was trimmed. Pass the id and the offset from the result's notice; returns up to ${RESULT_PAGE.toLocaleString("en-US")} characters and the next offset. Use only when the trimmed part matters.`,
      schema: { type: "object", additionalProperties: false, required: ["id"], properties: {
        id: { type: "string", description: "The id from the trimmed result's notice." },
        offset: { type: "number", description: "Where to start reading, in characters (0 or more)." },
      } },
      readOnly: true,
    }],
    close: async () => {},
    call: async (name, args) => {
      if (name !== "tool_result_read") throw new Error("This tool is unavailable.");
      return readSpilled(dir, args.id, args.offset);
    },
  };
}

/** Removes kept results older than a day from each conversation folder. Returns how many it removed. */
export async function sweepToolResults(dirs: readonly string[], now = Date.now()): Promise<number> {
  let removed = 0;
  for (const dir of dirs) {
    const folder = join(dir, TOOL_RESULTS_FOLDER);
    for (const name of await readdir(folder).catch(() => [] as string[])) {
      const info = await lstat(join(folder, name)).catch(() => null);
      if (info?.isFile() && now - info.mtimeMs >= RESULT_KEPT_MS) { await rm(join(folder, name), { force: true }); removed += 1; }
    }
  }
  return removed;
}
