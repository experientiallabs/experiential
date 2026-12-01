import { randomUUID } from "node:crypto";
import { appendFile, mkdtemp, open, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { runEnding, runnerAlive } from "./recovery.js";

const temporary: string[] = [];
afterEach(async () => { await Promise.all(temporary.splice(0).map((path) => rm(path, { recursive: true, force: true }))); });
async function directory() { const path = await mkdtemp(join(tmpdir(), "exp-desktop-recovery-")); temporary.push(path); return path; }
it("recovers a terminal event from a log larger than the history display limit", async () => {
  const root = await directory(); const path = join(root, "events.jsonl");
  const file = await open(path, "w"); await file.truncate(33 * 1024 * 1024); await file.close();
  await appendFile(path, `\n${JSON.stringify({ seq: 91, ts: 1, type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 1 })}\n`);
  expect(await runEnding(root)).toEqual({ ended: true, lastSeq: 91 });
});
it("retains the persisted sequence after a partial trailing event", async () => {
  const root = await directory();
  await writeFile(join(root, "events.jsonl"), '{"seq":12,"type":"text","delta":"partial');
  await writeFile(join(root, "status.json"), JSON.stringify({ lastSeq: 11 }));
  expect(await runEnding(root)).toEqual({ ended: false, lastSeq: 11 });
});
it("does not mistake an unrelated live process for a surviving runner", async () => {
  const root = await directory();
  await writeFile(join(root, "desktop-owner.json"), JSON.stringify({ pid: process.pid }));
  expect(await runnerAlive(root, randomUUID())).toBe(false);
});
