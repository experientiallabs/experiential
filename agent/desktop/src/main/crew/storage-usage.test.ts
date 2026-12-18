import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, stat, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import type { CrewRoster } from "../../shared.js";
import { profilePaths } from "./backup.js";
import { checkedCleanup, cleanupLogs, measureStorage } from "./storage-usage.js";

let root = "";
afterEach(async () => { if (root) await rm(root, { recursive: true, force: true }); });

it("measures per chat and cleans old or large event logs, never the newest run", async () => {
  root = await mkdtemp(join(tmpdir(), "crew-storage-"));
  const paths = profilePaths(root);
  const conversationId = randomUUID();
  const runs = [randomUUID(), randomUUID(), randomUUID()];
  for (const run of runs) {
    await mkdir(join(paths.conversations, conversationId, "runs", run), { recursive: true });
    await writeFile(join(paths.conversations, conversationId, "runs", run, "events.jsonl"), `${"x".repeat(99)}\n`.repeat(4000));
  }
  await writeFile(join(paths.conversations, conversationId, "session.jsonl"), "transcript");
  const old = new Date(Date.now() - 40 * 86_400_000);
  await utimes(join(paths.conversations, conversationId, "runs", runs[0]!, "events.jsonl"), old, old);
  const workspace = join(root, "private");
  await mkdir(workspace);
  await writeFile(join(workspace, "a.txt"), "12345");
  const roster = { bots: [{ id: randomUUID(), name: "Ada", conversationId, unread: false }], channels: [] } as unknown as CrewRoster;

  const usage = await measureStorage(paths, roster, () => workspace);
  expect(usage.chats[0]).toMatchObject({ name: "Ada", files: 5, logs: 1_200_000 });
  expect(usage.history).toBe(1_200_000 + "transcript".length);

  expect(await cleanupLogs(paths, roster, { deleteAfterDays: null, trimMiB: null }, new Set(), () => runs)).toEqual({ removed: 0, trimmed: 0, freed: 0 });
  expect((await cleanupLogs(paths, roster, { deleteAfterDays: 30, trimMiB: null }, new Set([conversationId]), () => runs)).removed).toBe(0);
  const result = await cleanupLogs(paths, roster, { deleteAfterDays: 30, trimMiB: 0.25 }, new Set(), () => runs);
  expect(result.removed).toBe(1);
  expect(result.trimmed).toBe(1);
  await expect(stat(join(paths.conversations, conversationId, "runs", runs[0]!, "events.jsonl"))).rejects.toThrow();
  const trimmed = await readFile(join(paths.conversations, conversationId, "runs", runs[1]!, "events.jsonl"), "utf8");
  expect(trimmed.length).toBeLessThanOrEqual(131_072);
  expect(trimmed.startsWith("x")).toBe(true);
  expect((await stat(join(paths.conversations, conversationId, "runs", runs[2]!, "events.jsonl"))).size).toBe(400_000);
  expect(await readFile(join(paths.conversations, conversationId, "session.jsonl"), "utf8")).toBe("transcript");
});

it("checks the cleanup limits", () => {
  expect(checkedCleanup({ deleteAfterDays: 7, trimMiB: null })).toEqual({ deleteAfterDays: 7, trimMiB: null });
  expect(() => checkedCleanup({ deleteAfterDays: 0, trimMiB: null })).toThrow("1 to 3,650");
  expect(() => checkedCleanup({ deleteAfterDays: null, trimMiB: 0.1 })).toThrow("0.25");
});
