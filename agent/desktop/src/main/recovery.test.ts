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
it("finds a long final event's sequence even when its status file is stale", async () => {
  const root = await directory();
  const event = { seq: 1, ts: 1, type: "run_start", runId: randomUUID(), model: "fake-model", prompt: "x".repeat(100_000), attachments: [], restored: false };
  await writeFile(join(root, "status.json"), JSON.stringify({ lastSeq: 0 }));
  await writeFile(join(root, "events.jsonl"), `${JSON.stringify(event)}\n`);
  expect(await runEnding(root)).toEqual({ ended: false, lastSeq: 1 });
  await appendFile(join(root, "events.jsonl"), '{"seq":2,"type":"text","delta":"partial');
  expect(await runEnding(root)).toEqual({ ended: false, lastSeq: 1 });
});
it("refuses uncertain recovery instead of reusing an older sequence number", async () => {
  const root = await directory();
  await writeFile(join(root, "status.json"), JSON.stringify({ lastSeq: 0 }));
  await writeFile(join(root, "events.jsonl"), JSON.stringify({ seq: 1, ts: 1, type: "text", delta: "x".repeat(2 * 1024 * 1024) }));
  await expect(runEnding(root)).rejects.toThrow("too large to recover");
});
