import { describe, expect, it } from "vitest";
import { AutomationEngine } from "./engine.js";
import { AutomationStore } from "./store.js";
import { bot, fakeHost, memoryFiles } from "./test-support.js";

const HOUR = 3_600_000;
const nova = bot("Nova");
const roster = { bots: [nova], channels: [] };
const chat = { kind: "bot" as const, id: nova.id };

async function setup(seed?: Record<string, unknown>) {
  const files = memoryFiles(seed);
  const store = new AutomationStore(files);
  await store.load();
  const host = fakeHost(roster);
  const engine = new AutomationEngine(store, host);
  return { files, store, host, engine };
}
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("AutomationEngine", () => {
  it("fires a one-off reminder when its time comes, then turns it off", async () => {
    const { store, host, engine } = await setup();
    await store.create({ name: "Stretch", instructions: "Remind me to stretch.", chat, schedule: { kind: "once", at: host.now() + 2 * 60_000 }, timeZone: "UTC" }, roster, "bot", host.now());
    await engine.start();
    expect(host.sent).toHaveLength(0);
    host.advance(2 * 60_000);
    await engine.tick(); await settle();
    expect(host.sent).toHaveLength(1);
    expect(host.sent[0]!.prompt).toContain("Remind me to stretch.");
    expect(store.automations[0]!.enabled).toBe(false);
    expect(store.runs[0]).toMatchObject({ status: "running", cause: "schedule", runId: "run-1" });
    host.busy.clear();
    engine.runEvents("conv-Nova", "run-1", [{ seq: 1, ts: 0, type: "text", delta: "Time to stretch!" }]);
    await engine.runEnded("conv-Nova", "run-1", "complete");
    expect(store.runs[0]).toMatchObject({ status: "done", summary: "Time to stretch!" });
    expect(host.notify).toHaveBeenCalledWith("Stretch finished", "Time to stretch!", chat);
    engine.close();
  });

  it("after downtime runs only the newest missed occurrence, late, and logs the others", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Hourly", instructions: "Check.", chat, schedule: { kind: "cron", expression: "0 * * * *" }, timeZone: "UTC" }, roster, "user", host.now());
    host.advance(2 * HOUR + 10 * 60_000); // two occurrences while the app was closed
    await engine.start(); await settle();
    expect(host.sent).toHaveLength(1);
    expect(store.runs.filter((run) => run.status === "missed")).toHaveLength(1);
    expect(store.runs.find((run) => run.status === "running")).toMatchObject({ cause: "late", dueAt: Date.parse("2026-12-17T10:00:00Z") });
    expect(store.missed).toBe(1);
    expect(store.get(automation.id).checkedAt).toBe(host.now());
    engine.close();
  });

  it("drops occurrences older than twelve hours instead of running them late", async () => {
    const { store, host, engine } = await setup();
    await store.create({ name: "Daily", instructions: "Brief.", chat, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" }, roster, "user", host.now());
    host.advance(24 * HOUR); // 09:00 passed 23 hours ago
    await engine.start(); await settle();
    expect(host.sent).toHaveLength(0);
    expect(store.runs.map((run) => run.status)).toEqual(["missed"]);
    engine.close();
  });

  it("skips or queues behind a busy bot by the overlap rule", async () => {
    const { store, host, engine } = await setup();
    host.busy.add("conv-Nova");
    const skip = (await store.create({ name: "Skip", instructions: "x", chat, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC", overlap: "skip" }, roster, "user", host.now())).automation;
    const queue = (await store.create({ name: "Queue", instructions: "y", chat, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC", overlap: "queue" }, roster, "user", host.now())).automation;
    expect((await engine.fire(skip, "schedule", host.now())).status).toBe("skipped");
    expect((await engine.fire(queue, "schedule", host.now())).status).toBe("queued");
    expect(engine.pendingFor(queue.id)).toBe(1);
    host.busy.clear();
    await engine.runEnded("conv-Nova", "someone-elses-run", "complete"); await settle();
    expect(host.sent.map((entry) => entry.prompt)).toEqual([expect.stringContaining("y")]);
    engine.close();
  });

  it("stops an unattended run at five declined tools and records the limit", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Cleanup", instructions: "Tidy.", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" }, roster, "user", host.now());
    await engine.fire(automation, "manual", host.now()); await settle();
    const declined = { seq: 1, ts: 0, type: "tool_end" as const, id: "t", name: "write", isError: true, output: "The user declined this tool request.", durationMs: 1 };
    engine.runEvents("conv-Nova", "run-1", [declined, declined, declined, declined]);
    expect(host.stop).not.toHaveBeenCalled();
    engine.runEvents("conv-Nova", "run-1", [declined]);
    expect(host.stop).toHaveBeenCalledWith("conv-Nova");
    host.busy.clear();
    await engine.runEnded("conv-Nova", "run-1", "aborted");
    expect(store.runs.at(-1)).toMatchObject({ status: "limit", detail: "Stopped after 5 tool requests were declined." });
    engine.close();
  });

  it("holds a run while the user must sign in, then runs it", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Brief", instructions: "x", chat, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" }, roster, "user", host.now());
    (host.send as unknown as { mockRejectedValueOnce(error: Error): void }).mockRejectedValueOnce(new Error("Sign in with Experiential to connect to the remote gateway."));
    await engine.fire(automation, "manual", host.now()); await settle(); await settle();
    expect(store.get(automation.id).needs?.reason).toBe("sign-in");
    expect(store.runs.at(-1)).toMatchObject({ status: "queued", detail: expect.stringMatching(/^Waiting for you: Sign in/) });
    // Held until the next check, then it starts and the hold clears when it finishes.
    await engine.tick(); await settle();
    expect(host.sent).toHaveLength(1);
    host.busy.clear();
    await engine.runEnded("conv-Nova", "run-1", "complete");
    expect(store.get(automation.id).needs).toBeUndefined();
    engine.close();
  });

  it("keeps edits, pauses and deletions across a restart, with undo", async () => {
    const { files, store, host } = await setup();
    const { automation } = await store.create({ name: "A", instructions: "x", chat, schedule: { kind: "weekdays", time: "08:30" }, timeZone: "UTC" }, roster, "user", host.now());
    await store.update(automation.id, { name: "B", enabled: false }, roster, host.now());
    const token = await store.remove(automation.id);
    await store.undo(token);
    const reloaded = new AutomationStore(files);
    await reloaded.load();
    expect(reloaded.automations).toEqual([expect.objectContaining({ id: automation.id, name: "B", enabled: false })]);
    await expect(store.undo(token)).rejects.toThrow(/no longer be undone/);
  });
});
