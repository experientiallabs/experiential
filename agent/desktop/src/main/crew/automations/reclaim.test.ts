import { mkdir, mkdtemp, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { healthReport } from "./health.js";
import { AutomationEngine } from "./engine.js";
import { findReclaimable, Reclaimer } from "./reclaim.js";
import { AutomationStore } from "./store.js";
import { bot, fakeHost, memoryFiles } from "./test-support.js";

let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "crew-reclaim-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });
const exists = (path: string) => stat(path).then(() => true, () => false);

async function folder() {
  await mkdir(join(root, "app/node_modules/left-pad"), { recursive: true });
  await writeFile(join(root, "app/node_modules/left-pad/index.js"), "x".repeat(1000));
  await mkdir(join(root, "tool/venv"), { recursive: true });
  await mkdir(join(root, "notes/venv"), { recursive: true });
  await writeFile(join(root, "tool/venv/pyvenv.cfg"), "home = /usr");
  await mkdir(join(root, "crate/target"), { recursive: true });
  await writeFile(join(root, "crate/Cargo.toml"), "[package]");
  await mkdir(join(root, "docs/target"), { recursive: true });
}

describe("idle reclaim", () => {
  it("finds only rebuildable folders, judged by what made them", async () => {
    await folder();
    const found = (await findReclaimable(root)).map((item) => [item.path.slice(root.length + 1), item.kind]).sort();
    expect(found).toEqual([["app/node_modules", "npm packages"], ["crate/target", "Rust build"], ["tool/venv", "Python environment"]]);
  });

  it("reports by default, deletes in auto mode only in idle private folders, and tells the bot once", async () => {
    await folder();
    const nova = bot("Nova"), orin = bot("Orin", "00000000-0000-4000-8000-0000000000aa");
    const store = new AutomationStore(memoryFiles()); await store.load();
    const host = fakeHost({ bots: [nova, orin], channels: [] });
    const reclaimer = new Reclaimer(store, { now: host.now, roster: host.roster, changed: () => {}, working: () => false,
      workspace: async (id) => id === nova.conversationId ? { path: root, private: true, updatedAt: host.now() - 8 * 86_400_000 } : { path: root, private: false, updatedAt: 0 } });
    const report = await reclaimer.run();
    expect(report).toMatchObject({ mode: "report", freedBytes: 0 });
    expect(report.items.map((item) => item.chat.id)).toEqual([nova.id, nova.id, nova.id]);
    expect(await exists(join(root, "app/node_modules"))).toBe(true);
    store.settings.reclaim = "auto";
    const removed = await reclaimer.run();
    expect(removed.freedBytes).toBeGreaterThanOrEqual(1000);
    expect(await exists(join(root, "app/node_modules"))).toBe(false);
    expect(await exists(join(root, "app/../docs/target"))).toBe(true);
    expect(reclaimer.noteFor({ kind: "bot", id: nova.id })).toContain("app/node_modules (npm packages)");
    expect(reclaimer.noteFor({ kind: "bot", id: nova.id })).toBeUndefined();
  });

  it("writes a health report that puts problems first", async () => {
    const nova = bot("Nova");
    const roster = { bots: [nova], channels: [] };
    const store = new AutomationStore(memoryFiles()); await store.load();
    const host = fakeHost(roster);
    const engine = new AutomationEngine(store, host);
    await store.create({ name: "Fine", instructions: "x", chat: { kind: "bot", id: nova.id }, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" }, roster, "user", host.now());
    const broken = (await store.create({ name: "Broken", instructions: "x", chat: { kind: "bot", id: nova.id }, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" }, roster, "user", host.now())).automation;
    broken.needs = { reason: "sign-in", detail: "Sign in again.", since: 0 };
    const report = healthReport(engine.snapshot({ webhookBase: "http://127.0.0.1:1", webhookProblem: null }));
    expect(report.automations.map((entry) => [entry.name, entry.level])).toEqual([["Broken", "problem"], ["Fine", "ok"]]);
    expect(report.lines[0]).toBe("2 automations on, 0 paused ones.");
  });
});
