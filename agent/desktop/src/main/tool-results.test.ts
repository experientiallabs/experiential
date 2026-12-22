import { mkdtemp, readdir, rm, utimes } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { readSpilled, RESULT_KEPT_MS, RESULT_PAGE, spilledNotice, spillResult, sweepToolResults, toolResultsSession } from "./tool-results.js";

let dir: string;
beforeEach(async () => { dir = await mkdtemp(join(tmpdir(), "tool-results-")); });
afterEach(async () => { await rm(dir, { recursive: true, force: true }); });

it("keeps a long result by id and reads it a page at a time, from its own conversation folder only", async () => {
  const text = "a".repeat(RESULT_PAGE) + "b".repeat(100);
  const id = await spillResult(dir, text);
  expect(spilledNotice(id, text.length, 500)).toContain(`id "${id}" and offset 500`);
  expect(await readSpilled(dir, id, 0)).toContain(`Next: offset ${RESULT_PAGE}.`);
  expect(await readSpilled(dir, id, RESULT_PAGE)).toBe(`${"b".repeat(100)}\n[End of the result.]`);
  const session = toolResultsSession(dir);
  expect(session.tools.map((tool) => tool.name)).toEqual(["tool_result_read"]);
  expect(await session.call("tool_result_read", { id, offset: RESULT_PAGE }, new AbortController().signal, async () => true)).toContain("[End of the result.]");
  await expect(readSpilled(dir, "../secret", 0)).rejects.toThrow(/id from the trimmed result/);
  await expect(readSpilled(await mkdtemp(join(tmpdir(), "other-")), id, 0)).rejects.toThrow(/no longer kept/);
});

it("sweeps results a day old", async () => {
  const old = await spillResult(dir, "old");
  const fresh = await spillResult(dir, "fresh");
  const day = new Date(Date.now() - RESULT_KEPT_MS - 1000);
  await utimes(join(dir, "tool-results", `${old}.txt`), day, day);
  expect(await sweepToolResults([dir])).toBe(1);
  expect(await readdir(join(dir, "tool-results"))).toEqual([`${fresh}.txt`]);
});
