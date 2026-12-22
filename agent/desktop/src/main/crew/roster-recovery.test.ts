import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { recoverDamagedRoster, restoreRosterCopy } from "./roster-recovery.js";

let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "roster-recovery-")); await mkdir(join(root, "backups")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });
const roster = (bots: number) => JSON.stringify({ version: 3, bots: Array.from({ length: bots }, (_, index) => ({ conversationId: `c${index}` })), channels: [] });

it("leaves a readable roster alone", async () => {
  await writeFile(join(root, "roster.json"), roster(1));
  expect(await recoverDamagedRoster(root)).toBeNull();
});

it("moves a damaged roster aside and offers the newest readable dated copy, which restores", async () => {
  await writeFile(join(root, "roster.json"), "{ garbage");
  await writeFile(join(root, "backups", "roster-20261201-100000-000.json"), roster(2));
  await writeFile(join(root, "backups", "roster-20261202-100000-000.json"), roster(3));
  await writeFile(join(root, "backups", "roster-20261203-100000-000.json"), "not json");
  const recovery = await recoverDamagedRoster(root, 42);
  expect(recovery).toEqual({ damaged: join(root, "roster.damaged-42.json"), copy: { name: "roster-20261202-100000-000.json", at: new Date(2026, 11, 2, 10).getTime(), bots: 3, channels: 0 } });
  expect(await readdir(root)).not.toContain("roster.json");
  expect(await readFile(join(root, "roster.damaged-42.json"), "utf8")).toBe("{ garbage");
  await restoreRosterCopy(root, recovery!.copy!.name);
  expect(JSON.parse(await readFile(join(root, "roster.json"), "utf8")).bots).toHaveLength(3);
  await expect(restoreRosterCopy(root, "../roster.json")).rejects.toThrow(/dated copy/);
});

it("says there is no copy when none reads", async () => {
  await writeFile(join(root, "roster.json"), "[]");
  expect((await recoverDamagedRoster(root))?.copy).toBeNull();
});
