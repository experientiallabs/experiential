import { existsSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { latestOccurrence, planCron } from "./plan.js";
import { type CronJob, CronStore, MAX_LOG_LINES } from "./store.js";

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "exp-code-crons-"));
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

const at = (iso: string) => Date.parse(iso);

function job(overrides: Partial<CronJob> = {}): CronJob {
  return { id: "abc123", schedule: "0 9 * * *", timeZone: "UTC", prompt: "hi", cwd: "/tmp", allowTools: [], budgetUsd: 1, maxTurns: 10, paused: false, createdAt: at("2026-12-01T00:00:00Z"), ...overrides };
}

describe("CronStore", () => {
  it("adds, finds by prefix, saves and removes crons with their state, logs and transcripts", () => {
    const store = new CronStore({ dir, now: () => 5 });
    const added = store.add({ schedule: "0 9 * * *", timeZone: "UTC", prompt: "p", cwd: "/x", allowTools: ["bash"], budgetUsd: 2, maxTurns: 3 });
    expect(added).toMatchObject({ paused: false, createdAt: 5, allowTools: ["bash"] });
    expect(store.get(added.id.slice(0, 3))?.id).toBe(added.id);
    store.save({ ...added, paused: true });
    expect(store.list().map((each) => each.paused)).toEqual([true]);
    store.saveState(added.id, { lastSlot: 7 });
    store.log(added.id, { kind: "skipped", at: 1, slot: 1, reason: "test" });
    mkdirSync(store.sessionDir(added.id), { recursive: true });
    writeFileSync(join(store.sessionDir(added.id), "a.jsonl"), "{}");
    store.remove(added.id);
    expect(store.list()).toEqual([]);
    expect(store.state(added.id)).toEqual({});
    expect(store.logs(added.id)).toEqual([]);
    expect(existsSync(store.sessionDir(added.id))).toBe(false);
  });

  it("ignores files that are not crons and lines cut short", () => {
    const store = new CronStore({ dir });
    mkdirSync(join(dir, "jobs"), { recursive: true });
    writeFileSync(join(dir, "jobs", "bad.json"), "{nope");
    writeFileSync(join(dir, "jobs", "other.json"), JSON.stringify({ id: "x" }));
    expect(store.list()).toEqual([]);
    store.log("j", { kind: "skipped", at: 1, slot: 1, reason: "a" });
    writeFileSync(join(dir, "logs", "j.jsonl"), `${readFileSync(join(dir, "logs", "j.jsonl"), "utf8")}{"kind":"ru`);
    expect(store.logs("j")).toHaveLength(1);
  });

  it("trims a long log to its newest lines", () => {
    const store = new CronStore({ dir });
    const filler = "x".repeat(200);
    for (let index = 0; index < 2 * MAX_LOG_LINES + 5; index++) store.log("j", { kind: "skipped", at: index, slot: index, reason: filler });
    const entries = store.logs("j");
    expect(entries.length).toBeLessThanOrEqual(2 * MAX_LOG_LINES);
    expect(entries.at(-1)?.at).toBe(2 * MAX_LOG_LINES + 4);
  });

  it("keeps only the newest transcripts", () => {
    const store = new CronStore({ dir });
    const sessions = store.sessionDir("j");
    mkdirSync(sessions, { recursive: true });
    for (let index = 0; index < 5; index++) {
      const file = join(sessions, `${index}.jsonl`);
      writeFileSync(file, "{}");
      utimesSync(file, index, index);
    }
    store.pruneSessions("j", 2);
    expect(["3.jsonl", "4.jsonl"].every((name) => existsSync(join(sessions, name)))).toBe(true);
    expect(existsSync(join(sessions, "0.jsonl"))).toBe(false);
  });

  it("lets one process at a time hold a cron's run lock, and replaces a dead holder's", () => {
    let alive = true;
    const store = new CronStore({ dir, alive: () => alive });
    const first = store.lock("j");
    expect("release" in first).toBe(true);
    const second = store.lock("j");
    expect(second).toMatchObject({ holder: { pid: process.pid } });
    expect(store.runningHolder("j")?.pid).toBe(process.pid);
    if ("release" in first) first.release();
    const third = store.lock("j");
    expect("release" in third).toBe(true);
    // The holder died without releasing (a crash): the next process takes the lock over.
    alive = false;
    const fourth = store.lock("j");
    expect("release" in fourth).toBe(true);
  });
});

describe("planCron", () => {
  it("runs the newest due time once and counts the times missed before it", () => {
    const daily = job();
    // Last handled Dec 2, 09:00; now Dec 5, 10:00: Dec 3, 4 and 5 were due.
    const plan = planCron(daily, { lastSlot: at("2026-12-02T09:00:00Z") }, at("2026-12-05T10:00:00Z"));
    expect(plan.due).toBe(at("2026-12-05T09:00:00Z"));
    expect(plan.missed).toEqual([at("2026-12-03T09:00:00Z"), at("2026-12-04T09:00:00Z")]);
    expect(plan.missedCount).toBe(2);
    expect(plan.next).toBe(at("2026-12-06T09:00:00Z"));
  });

  it("has nothing due before the first time after creation, or when paused", () => {
    expect(planCron(job(), {}, at("2026-12-01T08:00:00Z")).due).toBeUndefined();
    expect(planCron(job(), {}, at("2026-12-01T09:00:00Z")).due).toBe(at("2026-12-01T09:00:00Z"));
    const paused = planCron(job({ paused: true }), {}, at("2026-12-05T10:00:00Z"));
    expect(paused.due).toBeUndefined();
    expect(paused.missedCount).toBe(0);
  });

  it("finds the newest of many missed frequent runs without listing them all", () => {
    const often = job({ schedule: "*/5 * * * *" });
    const plan = planCron(often, { lastSlot: at("2026-12-01T00:00:00Z") }, at("2026-12-20T00:02:00Z"));
    expect(plan.due).toBe(at("2026-12-20T00:00:00Z"));
    expect(plan.missed).toHaveLength(50);
    expect(plan.missedCount).toBe(19 * 288 - 1);
  });

  it("catches up across a clock change in the cron's zone", () => {
    const nine = job({ schedule: "30 2 * * *", timeZone: "America/New_York" });
    expect(latestOccurrence({ kind: "cron", expression: nine.schedule }, nine.timeZone, at("2026-03-07T12:00:00Z"), at("2026-03-08T12:00:00Z"))).toBe(at("2026-03-08T07:30:00Z"));
  });
});
