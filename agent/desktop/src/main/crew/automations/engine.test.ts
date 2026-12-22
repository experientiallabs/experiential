import { describe, expect, it } from "vitest";
import { AutomationEngine, LOST_TURN_MS } from "./engine.js";
import { sourceHash } from "./store.js";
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

  it("retries a failed run after 2, 10 and 30 minutes, then needs the user", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Sync", instructions: "x", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" }, roster, "user", host.now());
    await engine.fire(automation, "manual", host.now()); await settle();
    for (const [index, minutes] of [2, 10, 30].entries()) {
      host.busy.clear();
      await engine.runEnded("conv-Nova", `run-${index + 1}`, "error");
      expect(store.get(automation.id).retryAt).toBe(host.now() + minutes * 60_000);
      host.advance(minutes * 60_000);
      await engine.tick(); await settle();
      expect(store.runs.at(-1)).toMatchObject({ cause: "retry", status: "running" });
    }
    host.busy.clear();
    await engine.runEnded("conv-Nova", "run-4", "error");
    expect(store.get(automation.id)).toMatchObject({ needs: { reason: "failing" } });
    expect(store.get(automation.id).retryAt).toBeUndefined();
    engine.close();
  });

  it("stops a run that has sent no news for fifteen minutes and retries it", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Quiet", instructions: "x", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" }, roster, "user", host.now());
    await engine.fire(automation, "manual", host.now()); await settle();
    engine.runEvents("conv-Nova", "run-1", [{ seq: 1, ts: 0, type: "text", delta: "hm" }]);
    host.advance(LOST_TURN_MS);
    await engine.tick();
    expect(host.stop).toHaveBeenCalledWith("conv-Nova");
    host.busy.clear();
    await engine.runEnded("conv-Nova", "run-1", "aborted");
    expect(store.runs.at(-1)).toMatchObject({ status: "failed", detail: expect.stringMatching(/^No progress for 15 minutes; stopped\. Retrying at/) });
    engine.close();
  });

  it("judges a run whose send never returns lost as well, and stops it once it starts (B11)", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Hung", instructions: "x", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" }, roster, "user", host.now());
    let release!: () => void;
    const original = host.send;
    host.send = (async (...args: Parameters<typeof original>) => { await new Promise<void>((resolve) => { release = resolve; }); return original(...args); }) as typeof original;
    await engine.fire(automation, "manual", host.now()); await settle();
    host.advance(LOST_TURN_MS);
    await engine.tick();
    release(); await settle(); await settle();
    expect(host.stop).toHaveBeenCalledWith("conv-Nova");
    host.busy.clear();
    await engine.runEnded("conv-Nova", "run-1", "aborted");
    expect(store.runs.at(-1)).toMatchObject({ status: "failed", cutOff: "lost", detail: expect.stringMatching(/^No progress for 15 minutes/) });
    engine.close();
  });

  it("needs the person for a run refused for credits: no retry, one needs-you notice (B12)", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Paid", instructions: "x", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" }, roster, "user", host.now());
    await engine.fire(automation, "manual", host.now()); await settle();
    engine.runEvents("conv-Nova", "run-1", [{ seq: 1, ts: 0, type: "error", message: "402 Insufficient credits: your balance is empty." }]);
    host.busy.clear();
    await engine.runEnded("conv-Nova", "run-1", "error");
    expect(store.get(automation.id)).toMatchObject({ needs: { reason: "credits" } });
    expect(store.get(automation.id).retryAt).toBeUndefined();
    expect(host.notify).toHaveBeenCalledTimes(1);
    expect(host.notify).toHaveBeenCalledWith("Paid needs you", expect.stringContaining("Insufficient credits"), chat, "needs-you");
    engine.close();
  });

  it("keeps the computer awake for a check-back due within the hour (A-1187)", async () => {
    const { store, host, engine } = await setup();
    store.settings.keepAwake = true;
    store.waits.push({ id: "w", chat, botId: nova.id, label: "Look again", condition: { kind: "time", at: host.now() + 30 * 60_000 }, followUp: "", createdAt: host.now(), endsAt: host.now() + 30 * 60_000, checks: 0 });
    await engine.tick();
    expect(host.keepAwake).toHaveBeenLastCalledWith(true);
    store.waits = [];
    await engine.tick();
    expect(host.keepAwake).toHaveBeenLastCalledWith(false);
    engine.close();
  });

  it("on battery, a check-back due soon does not hold the computer awake; back on mains it does (GP-19)", async () => {
    const { store, host, engine } = await setup();
    let battery = true;
    (host as { onBattery?: () => boolean }).onBattery = () => battery;
    store.settings.keepAwake = true;
    store.waits.push({ id: "w", chat, botId: nova.id, label: "Look again", condition: { kind: "time", at: host.now() + 30 * 60_000 }, followUp: "", createdAt: host.now(), endsAt: host.now() + 30 * 60_000, checks: 0 });
    await engine.tick();
    expect(host.keepAwake).toHaveBeenLastCalledWith(false);
    battery = false;
    await engine.tick();
    expect(host.keepAwake).toHaveBeenLastCalledWith(true);
    engine.close();
  });

  it("needs the person when a run runs out of its own time: no retry, Run now clears it (GP-19)", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Long", instructions: "x", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC", timeoutMinutes: 5 }, roster, "user", host.now());
    await engine.fire(automation, "manual", host.now()); await settle();
    engine.runEvents("conv-Nova", "run-1", [{ seq: 1, ts: 0, type: "text", delta: "working" }]);
    host.advance(5 * 60_000);
    await engine.tick();
    expect(host.stop).toHaveBeenCalledWith("conv-Nova");
    host.busy.clear();
    await engine.runEnded("conv-Nova", "run-1", "aborted");
    expect(store.runs.at(-1)).toMatchObject({ status: "limit", detail: expect.stringMatching(/^Stopped after 5 minutes/) });
    expect(store.get(automation.id)).toMatchObject({ needs: { reason: "timed-out" } });
    expect(store.get(automation.id).retryAt).toBeUndefined();
    expect(host.notify).toHaveBeenCalledWith("Long needs you", expect.stringMatching(/^Stopped after 5 minutes/), chat, "needs-you");
    engine.close();
  });

  it("folds busy skips into one counted row, and tries a rate limit again in 15 seconds (GP-20)", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Tick", instructions: "x", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" }, roster, "user", host.now());
    host.busy.add("conv-Nova");
    for (let index = 0; index < 5; index++) await engine.fire(automation, "schedule", host.now() + index * 60_000);
    expect(store.runs).toHaveLength(1);
    expect(store.runs[0]).toMatchObject({ status: "skipped", skippedCount: 5, detail: "Skipped 5 scheduled runs: the bot was still working." });
    await engine.fire(automation, "schedule", host.now() + 61 * 60_000);
    expect(store.runs[0]).toMatchObject({ status: "missed", skippedCount: 6 });
    host.busy.clear();
    await engine.fire(automation, "manual", host.now()); await settle();
    const runId = host.sent.at(-1)!.runId;
    engine.runEvents("conv-Nova", runId, [{ seq: 1, ts: 0, type: "error", message: "429 Too Many Requests" }]);
    host.busy.clear();
    await engine.runEnded("conv-Nova", runId, "error");
    expect(store.get(automation.id).retryAt).toBe(host.now() + 15_000);
    host.advance(15_000);
    await engine.tick(); await settle();
    expect(store.runs.at(-1)).toMatchObject({ cause: "retry", retriedAfter: "rate-limit" });
    engine.close();
  });

  it("picks up runs the app was closed during", async () => {
    const { files, store, host } = await setup();
    const { automation } = await store.create({ name: "Cut", instructions: "x", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" }, roster, "user", host.now());
    store.runs.push({ id: "r", automationId: automation.id, name: "Cut", chat, cause: "schedule", dueAt: host.now(), status: "running" });
    await store.saveRuns();
    const reopened = new AutomationStore(files); await reopened.load();
    const engine = new AutomationEngine(reopened, host);
    await engine.start();
    expect(reopened.runs[0]).toMatchObject({ status: "failed", detail: "The app closed during this run." });
    expect(reopened.get(automation.id).retryAt).toBe(host.now() + 60_000);
    engine.close();
  });

  it("batches app events that arrive while one waits", async () => {
    const { store, host, engine } = await setup();
    host.busy.add("conv-Nova");
    const { automation } = await store.create({ kind: "app", name: "Issues", instructions: "Triage.", chat, timeZone: "UTC", app: { connectorId: "github", tool: "list_issues", args: {} } }, roster, "user", host.now());
    const first = await engine.fire(automation, "app", host.now(), "#1");
    const second = await engine.fire(automation, "app", host.now(), "#2");
    expect(second.id).toBe(first.id);
    expect(first.events).toBe(2);
    host.busy.clear();
    await engine.runEnded("conv-Nova", "x", "complete"); await settle();
    expect(host.sent[0]!.prompt).toMatch(/<event>\n#1\n<\/event>\n<event>\n#2\n<\/event>/);
    engine.close();
  });

  it("runs a routine's program first: holds it until approved, and skips the model when told", async () => {
    const { store, host } = await setup();
    const prepare = async (automation: { script?: { source: string; approvedHash?: string } }) => {
      if (automation.script?.approvedHash !== sourceHash(automation.script!.source)) throw new Error("Approve its program on the Automations page before it runs.");
      return automation.script!.source.includes("false") ? { skip: "Its program found nothing to do, so the model did not run." } : { note: "found 3" };
    };
    const engine = new AutomationEngine(store, { ...host, prepare: (automation) => prepare(automation) });
    const draft = { name: "Check", instructions: "x", chat, schedule: { kind: "daily" as const, time: "23:00" }, timeZone: "UTC", script: { source: "return false", tools: [] } };
    const byBot = (await store.create(draft, roster, "bot", host.now())).automation;
    expect(byBot.needs?.reason).toBe("approval");
    await engine.fire(byBot, "manual", host.now()); await settle();
    expect(store.runs.at(-1)).toMatchObject({ status: "queued", detail: expect.stringMatching(/^Waiting for you: Approve/) });
    await store.approveScript(byBot.id, host.now());
    await engine.tick(); await settle();
    expect(store.runs.at(-1)).toMatchObject({ status: "done", summary: "Its program found nothing to do, so the model did not run." });
    expect(host.sent).toHaveLength(0);
    const byUser = (await store.create({ ...draft, name: "Check 2", script: { source: "return 'found'", tools: [] } }, roster, "user", host.now())).automation;
    await engine.fire(byUser, "manual", host.now()); await settle();
    expect(host.sent[0]!.prompt).toContain("found 3");
    engine.close();
  });
});
