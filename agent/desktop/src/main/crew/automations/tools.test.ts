import { describe, expect, it, vi } from "vitest";
import type { CrewRunPlan } from "../../crew-features/types.js";
import { AutomationEngine } from "./engine.js";
import { AutomationStore } from "./store.js";
import { bot, fakeHost, memoryFiles } from "./test-support.js";
import { automationInstructions, automationTools, draftFromArgs, type ToolHost } from "./tools.js";
import { WaitWatcher, type WaitProbes } from "./waits.js";
import { GoalManager } from "./goals.js";
import { textOf } from "../../crew-features/context.fixture.js";

const nova = bot("Nova"), orin = bot("Orin", "00000000-0000-4000-8000-0000000000aa");
const roster = { bots: [nova, orin], channels: [] };

async function setup(probes?: Partial<WaitProbes>) {
  const store = new AutomationStore(memoryFiles());
  await store.load();
  const host = fakeHost(roster);
  const engine = new AutomationEngine(store, host);
  const waits = new WaitWatcher(store, engine, { now: host.now, roster: host.roster, working: host.working, changed: () => {}, report: () => {} },
    { url: async () => false, file: async () => false, process: async () => true, ...probes });
  const goals = new GoalManager(store, engine, { now: host.now, roster: host.roster, changed: () => {}, stop: host.stop });
  const toolHost: ToolHost = { goals, now: host.now, roster: host.roster, engine, waits, webhookBase: () => "http://127.0.0.1:4000",
    changed: async () => {}, remove: (id) => store.remove(id), runNow: async (automation) => { await engine.fire(automation, "manual", host.now()); } };
  const plan: CrewRunPlan = { chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, prompt: "", speaker: nova, teammates: [] };
  const tools = Object.fromEntries(automationTools(plan, store, toolHost).map((tool) => [tool.name, tool]));
  const call = (name: string, args: Record<string, unknown>) => tools[name]!.run(args, { plan, signal: new AbortController().signal });
  return { store, host, engine, waits, call, plan, toolHost };
}

describe("automation tools", () => {
  it("create a reminder in two minutes, then pause, resume and delete it", async () => {
    const { store, call } = await setup();
    const created = await call("trigger", { action: "create", name: "Stretch", instructions: "Remind me to stretch.", schedule: { kind: "once", in_minutes: 2 }, time_zone: "UTC" });
    const id = /automation_id: (\S+)/.exec(textOf(created))![1]!;
    expect(created).toMatch(/^Set up: Once on Dec 17 at 8:02 AM, Nova: Stretch/);
    expect(created).toMatch(/undo_token: \S+/);
    expect(store.get(id).createdBy).toBe("bot");
    expect(await call("trigger", { action: "pause", trigger_id: id })).toContain("Paused");
    expect(await call("trigger", { action: "resume", trigger_id: id })).toContain("Resumed");
    expect(await call("trigger_info", {})).toContain("Stretch");
    const deleted = await call("delete_trigger", { trigger_id: id });
    expect(deleted).toMatch(/undo_token/);
    expect(store.automations).toHaveLength(0);
  });

  it("shows a webhook's address but never its secret", async () => {
    const { call, store } = await setup();
    const created = await call("trigger", { action: "create", kind: "webhook", name: "Deploys", instructions: "x", webhook_event_types: ["push"] });
    const id = /automation_id: (\S+)/.exec(textOf(created))![1]!;
    expect(created).toContain(`http://127.0.0.1:4000/hooks/${store.get(id).webhook!.token}`);
    expect(created).not.toContain(store.secret(id));
  });

  it("refuses changes during a run started by an outside event", async () => {
    const { call, engine } = await setup();
    vi.spyOn(engine, "causeOf").mockReturnValue("webhook");
    await expect(call("trigger", { action: "create", name: "x", instructions: "y", schedule: { kind: "daily", time: "09:00" } })).rejects.toThrow(/outside event/);
  });

  it("checks back once at the chosen time, with limits", async () => {
    const { call, host, waits, store } = await setup();
    const result = await call("check_back", { in_minutes: 30, note: "See if the build passed" });
    expect(result).toMatch(/wait_id: \S+/);
    await waits.tick();
    expect(host.sent).toHaveLength(0);
    host.advance(30 * 60_000);
    await waits.tick();
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(host.sent[0]!.prompt).toContain("See if the build passed");
    expect(store.runs.at(-1)).toMatchObject({ cause: "check-back" });
    // GP-20: up to 90 days, dated beyond a week; past that refused.
    expect(await call("check_back", { in_minutes: 129_600, note: "In three months" })).toMatch(/^Will check back [A-Z][a-z]{2} \d{1,2}, \d{4}/);
    await expect(call("check_back", { in_minutes: 129_601, note: "x" })).rejects.toThrow(/90 days/);
  });

  it("waits for a file, then times out another wait", async () => {
    let exists = false;
    const { call, host, waits } = await setup({ file: async () => exists });
    await call("wait_until", { label: "report", kind: "file", path: "/tmp/report.txt", follow_up: "Summarize it" });
    await call("wait_until", { label: "site", kind: "url", url: "https://example.com", hours: 1 });
    await waits.tick();
    expect(host.sent).toHaveLength(0);
    exists = true;
    await waits.tick();
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(host.sent[0]!.prompt).toContain('The wait "report" is over');
    host.busy.clear();
    host.advance(2 * 3_600_000);
    await waits.tick();
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(host.sent[1]!.prompt).toContain("timed out");
    expect(await call("list_waits", {})).toBe("No open waits.");
  });

  it("waits on threads' requests: one follow-up when they succeed, none when one fails (D-040)", async () => {
    const { store, host, waits, call } = await setup();
    await call("wait_until", { label: "Research done", kind: "request", threads: ["thread-aaaa-1"], until: "succeeded" });
    await waits.runEnded("thread-aaaa-1", "r1", "complete");
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(host.sent).toHaveLength(1);
    expect(host.sent[0]!.prompt).toContain('The wait "Research done" is over');
    expect(store.waits).toEqual([]);
    await waits.runEnded("thread-aaaa-1", "r2", "complete");
    expect(host.sent).toHaveLength(1);
    await call("wait_until", { label: "Both", kind: "request", threads: ["thread-bbbb-1", "thread-cccc-1"], until: "succeeded", mode: "all" });
    await waits.runEnded("thread-bbbb-1", "r3", "error");
    expect(store.waits).toEqual([]);
    expect(host.sent).toHaveLength(1);
  });

  it("waits for a URL to stop answering, a file to change, a process to start and a thread to finish (GP-20)", async () => {
    let up = true, mtime = 1, running = false;
    const { store, host, waits, call } = await setup({ url: async () => up, mtime: async () => mtime, process: async () => running });
    await call("wait_until", { label: "Site down", kind: "url-missing", url: "https://example.com" });
    await call("wait_until", { label: "Log moved", kind: "file-changed", path: "/tmp/log.txt" });
    await call("wait_until", { label: "Build starts", kind: "process-running", process: "make" });
    await call("wait_until", { label: "Thread done", kind: "thread-idle", thread: "thread-aaaa-1" });
    host.busy.add("thread-aaaa-1");
    host.busy.add("conv-Nova");
    await waits.tick();
    expect(store.waits.map((wait) => wait.label)).toEqual(["Site down", "Log moved", "Build starts", "Thread done"]);
    up = false; mtime = 2; running = true; host.busy.delete("thread-aaaa-1");
    host.advance(3 * 60_000);
    await waits.tick();
    expect(store.waits).toEqual([]);
  });

  it("refuses a check-back in a turn a teammate handed over (GP-20)", async () => {
    const { store, toolHost } = await setup();
    const handed: CrewRunPlan = { chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, prompt: "Orin handed you this task", speaker: nova, teammates: [], origin: "hand-off" };
    const tool = automationTools(handed, store, toolHost).find((entry) => entry.name === "check_back")!;
    await expect(Promise.resolve(tool.run({ in_minutes: 60, note: "x" }, { plan: handed, signal: new AbortController().signal }))).rejects.toThrow(/handed to you by a teammate/);
  });

  it("caps check-backs at ten per chat", async () => {
    const { call } = await setup();
    for (let index = 0; index < 10; index += 1) await call("check_back", { in_minutes: 60 + index, note: `n${index}` });
    await expect(call("check_back", { in_minutes: 90, note: "x" })).rejects.toThrow(/10 check-backs/);
  });

  it("maps weekday names and tells the bot its automations", async () => {
    const { call, store, plan, toolHost } = await setup();
    expect(draftFromArgs({ schedule: { kind: "weekly", time: "09:00", days: ["Monday", "fri"] } }, 0).schedule).toMatchObject({ days: [1, 5] });
    await call("trigger", { action: "create", name: "Standup", instructions: "x", schedule: { kind: "weekdays", time: "09:00" }, time_zone: "UTC" });
    expect(automationInstructions(plan, store, toolHost)).toContain("Every weekday at 9 AM, Nova: Standup");
  });
});
