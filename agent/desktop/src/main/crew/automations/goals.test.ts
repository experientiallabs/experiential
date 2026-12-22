import { describe, expect, it, vi } from "vitest";
import { AutomationEngine } from "./engine.js";
import { GoalManager } from "./goals.js";
import { AutomationStore, PROGRESS_WRITE_MS } from "./store.js";
import { bot, fakeHost, memoryFiles } from "./test-support.js";

const nova = bot("Nova");
const roster = { bots: [nova], channels: [] };
const chat = { kind: "bot" as const, id: nova.id };
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

async function setup() {
  const store = new AutomationStore(memoryFiles());
  await store.load();
  const host = fakeHost(roster);
  const engine = new AutomationEngine(store, host);
  const goals = new GoalManager(store, engine, { now: host.now, roster: host.roster, changed: () => {}, stop: host.stop });
  /** Ends the current fake run with a cost and a reply. */
  const finish = async (runId: string, costUsd = 0.1, status: "complete" | "aborted" = "complete") => {
    engine.runEvents("conv-Nova", runId, [{ seq: 1, ts: 0, type: "turn", model: "m", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd, durationMs: 1, stopReason: "stop" }, { seq: 2, ts: 0, type: "text", delta: "progress" }]);
    host.busy.clear();
    await engine.runEnded("conv-Nova", runId, status);
    await settle(); await settle();
  };
  return { store, host, engine, goals, finish };
}

describe("GoalManager", () => {
  it("writes progress notes at most once per interval, and the last note lands (GP-20)", async () => {
    const files = memoryFiles();
    const store = new AutomationStore(files);
    await store.load();
    const host = fakeHost(roster);
    const goals = new GoalManager(store, new AutomationEngine(store, host), { now: host.now, roster: host.roster, changed: () => {}, stop: host.stop });
    await goals.start(chat, "Ship it", { maxTurns: 5 });
    await settle();
    vi.useFakeTimers();
    try {
      const written = () => (files.data["goals.json"] as { goals: { progress?: string }[] } | undefined)?.goals.at(-1)?.progress;
      const writes = vi.spyOn(files, "writeJson");
      for (const note of ["one", "two", "three"]) await goals.progress("conv-Nova", note);
      expect(writes.mock.calls.filter(([file]) => file === "goals.json")).toHaveLength(0);
      await vi.advanceTimersByTimeAsync(PROGRESS_WRITE_MS);
      expect(writes.mock.calls.filter(([file]) => file === "goals.json")).toHaveLength(1);
      expect(written()).toBe("three");
    } finally { vi.useRealTimers(); }
  });


  it("keeps working turn after turn until the bot calls goal_done", async () => {
    const { host, goals, finish, store } = await setup();
    const goal = await goals.start(chat, "Ship the release notes", { maxTurns: 5 });
    await settle();
    expect(host.sent[0]!.prompt).toContain("Goal: Ship the release notes");
    await finish("run-1");
    expect(host.sent[1]!.prompt).toContain("Turn 2 of 5");
    goals.done("conv-Nova", "Notes shipped.");
    await finish("run-2");
    expect(store.goals[0]).toMatchObject({ id: goal.id, status: "done", turns: 2, credits: 20, progress: "Notes shipped." });
    expect(host.sent).toHaveLength(2);
    expect(store.runs.map((run) => run.cause)).toEqual(["goal", "goal"]);
  });

  it("stops at its turn and credit budgets", async () => {
    const turns = await setup();
    await turns.goals.start(chat, "Loop", { maxTurns: 2 });
    await settle();
    await turns.finish("run-1");
    await turns.finish("run-2");
    expect(turns.store.goals[0]).toMatchObject({ status: "limit", detail: "Used all 2 turns before it was done." });

    const credits = await setup();
    await credits.goals.start(chat, "Spend", { maxCredits: 5 });
    await settle();
    credits.engine.runEvents("conv-Nova", "run-1", [{ seq: 1, ts: 0, type: "turn", model: "m", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd: 0.06, durationMs: 1, stopReason: "stop" }]);
    expect(credits.host.stop).toHaveBeenCalledWith("conv-Nova");
    credits.host.busy.clear();
    await credits.engine.runEnded("conv-Nova", "run-1", "aborted"); await settle();
    expect(credits.store.goals[0]).toMatchObject({ status: "limit", detail: "Stopped at its budget of 5 credits." });
  });

  it("stops when the user stops it, and refuses a second goal in one chat", async () => {
    const { goals, store, host, engine } = await setup();
    const goal = await goals.start(chat, "Long task", {});
    await settle();
    await expect(goals.start(chat, "Another", {})).rejects.toThrow(/already working on a goal/);
    await goals.stop(goal.id);
    expect(host.stop).toHaveBeenCalledWith("conv-Nova");
    host.busy.clear();
    await engine.runEnded("conv-Nova", "run-1", "aborted"); await settle();
    expect(store.goals[0]).toMatchObject({ status: "stopped", detail: "Stopped by you." });
    expect(host.sent).toHaveLength(1);
  });

  it("picks up a goal the last session left working within its budget (GP-58)", async () => {
    const { goals, store, host } = await setup();
    store.goals.push({ id: "g2", chat, conversationId: "conv-Nova", goal: "Ship it", status: "working", budget: { maxTurns: 5, maxCredits: 100, maxMinutes: 600 }, turns: 1, credits: 2, startedAt: host.now(), runIds: [] });
    await goals.recover();
    expect(store.goals[0]!.status).toBe("working");
    await goals.resume(); await settle();
    expect(host.sent.at(-1)!.prompt).toContain("Pick it up where you were.");
  });

  it("marks goals the last session left working past their budget as cut off", async () => {
    const { goals, store } = await setup();
    store.goals.push({ id: "g", chat, conversationId: "conv-Nova", goal: "x", status: "working", budget: { maxTurns: 1, maxCredits: 1, maxMinutes: 1 }, turns: 0, credits: 0, startedAt: 0, runIds: [] });
    await goals.recover();
    expect(store.goals[0]).toMatchObject({ status: "failed", detail: "The app closed while it worked." });
  });
});
