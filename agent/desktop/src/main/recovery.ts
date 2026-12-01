import { execFile } from "node:child_process";
import { open, readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout } from "node:timers/promises";
import { promisify } from "node:util";
import { parseRunEvent } from "../../../src/runner/protocol.js";

const execute = promisify(execFile);

/** Match the unique run argument, so a reused PID cannot block an unrelated conversation. */
export async function runnerAlive(directory: string, runId: string): Promise<boolean> {
  let pid: unknown;
  try { pid = (JSON.parse(await readFile(join(directory, "desktop-owner.json"), "utf8")) as { pid?: unknown }).pid; }
  catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return false; throw error; }
  if (typeof pid !== "number" || !Number.isSafeInteger(pid) || pid <= 1) throw new Error("Invalid desktop process receipt.");
  try {
    const { stdout } = await execute("/bin/ps", ["-ww", "-p", String(pid), "-o", "stat=", "-o", "command="], { timeout: 2000, maxBuffer: 64 * 1024 });
    return !stdout.trimStart().startsWith("Z") && stdout.split(/\s+/).includes(runId);
  } catch (error) {
    if ((error as { code?: unknown }).code === 1) return false;
    throw error;
  }
}
export async function waitForPreviousRunner(directory: string, runId: string): Promise<void> {
  const until = Date.now() + 5000;
  while (await runnerAlive(directory, runId)) {
    if (Date.now() >= until) throw new Error("A previous agent is still stopping. Wait a moment before continuing this conversation.");
    await setTimeout(100);
  }
}

/** Recovery reads a bounded tail, independently of the history display's size limit. */
export async function runEnding(directory: string): Promise<{ ended: boolean; lastSeq: number }> {
  let lastSeq = 0;
  try {
    const status = JSON.parse(await readFile(join(directory, "status.json"), "utf8")) as { lastSeq?: unknown };
    if (typeof status.lastSeq === "number" && Number.isSafeInteger(status.lastSeq)) lastSeq = Math.max(0, status.lastSeq);
  } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT" && !(error instanceof SyntaxError)) throw error; }
  const file = await open(join(directory, "events.jsonl"), "r").catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return null;
    throw error;
  });
  if (!file) return { ended: false, lastSeq };
  try {
    const size = (await file.stat()).size;
    const buffer = Buffer.alloc(Math.min(size, 64 * 1024));
    const { bytesRead } = await file.read(buffer, 0, buffer.length, Math.max(0, size - buffer.length));
    const events = buffer.subarray(0, bytesRead).toString("utf8").split("\n").flatMap((line) => { const event = parseRunEvent(line); return event ? [event] : []; });
    return { ended: events.some((event) => event.type === "run_end"), lastSeq: Math.max(lastSeq, ...events.map((event) => event.seq)) };
  } finally { await file.close(); }
}
