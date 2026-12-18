import { describe, expect, it, vi } from "vitest";
import type { CrewConnectorSession } from "../../crew-features/types.js";
import { AppEventPoller, chosenSession } from "./app-events.js";
import { AutomationEngine } from "./engine.js";
import { healthReport } from "./health.js";
import { heldSummary, holdText } from "./holds.js";
import { AutomationStore } from "./store.js";
import { bot, fakeHost, memoryFiles } from "./test-support.js";
import type { RunHold } from "./types.js";
import type { Conversation } from "../../../shared.js";

/** Cross-package links: task bubbles' payloads (C-080), picked-up runs (C-086), holds (A-1124), app accounts (A-1082). */
const nova = bot("Nova");
const roster = { bots: [nova], channels: [] };
const chat = { kind: "bot" as const, id: nova.id };
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
const DAY = 24 * 3_600_000;

async function setup(hold: () => RunHold | null = () => null) {
  const store = new AutomationStore(memoryFiles());
  await store.load();
  const host = Object.assign(fakeHost(roster), { hold: vi.fn(() => hold()) });
  const engine = new AutomationEngine(store, host);
  return { store, host, engine };
}

describe("task bubbles and notes", () => {
  it("keeps a webhook's event on its run, out of the snapshot, for View event payload", async () => {
    const { store, engine } = await setup();
    const { automation } = await store.create({ kind: "webhook", name: "Leads", instructions: "Draft a follow-up.", chat, timeZone: "UTC" }, roster, "user", Date.now());
    const run = await engine.fire(automation, "webhook", Date.now(), "Event type: lead\n{\"name\":\"Ada\"}");
    expect(store.runs[0]!.payload).toContain("Ada");
    const shown = engine.snapshot({ webhookBase: null, webhookProblem: null }).runs[0]!;
    expect(shown.payload).toBeUndefined();
    expect(shown.hasPayload).toBe(true);
    expect(engine.payload(run.id)).toContain("\"name\":\"Ada\"");
    expect(engine.payload("missing")).toBeNull();
    engine.close();
  });

  it("names the app an app-event run came from", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ kind: "app", name: "Issues", instructions: "Triage.", chat, timeZone: "UTC", app: { connectorId: "github", tool: "github_list_issues" } }, roster, "user", host.now());
    automation.app!.connectorName = "GitHub";
    const run = await engine.fire(automation, "app", host.now(), "GitHub github_list_issues now returns:\n#2 Crash");
    expect(run).toMatchObject({ source: "GitHub", payload: expect.stringContaining("#2 Crash") });
    engine.close();
  });

  it("marks the retry of a run the app closed during as picked up again after a restart", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Daily", instructions: "Brief.", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" }, roster, "user", host.now());
    await engine.fire(automation, "manual", host.now()); await settle();
    expect(store.runs[0]!.status).toBe("running");
    // The app quits mid-run; the next start marks it cut off and retries a minute later.
    const restarted = new AutomationEngine(store, host);
    host.busy.clear();
    await restarted.start();
    expect(store.runs[0]).toMatchObject({ status: "failed", cutOff: "restart" });
    host.advance(61_000);
    await restarted.tick(); await settle();
    expect(store.runs.at(-1)).toMatchObject({ cause: "retry", pickedUp: "restart" });
    engine.close(); restarted.close();
  });
});

describe("holds (A-1124)", () => {
  const cap: RunHold = { reason: "cap", credits: 500, period: "day", resetsAt: Date.parse("2026-12-18T00:00:00Z") };

  it("says why in one line", () => {
    const now = Date.parse("2026-12-17T08:00:00Z");
    expect(holdText(cap, "bot", "UTC", now)).toBe("this bot's daily usage cap (500 credits) is reached. Runs start again tomorrow 12:00 AM");
    expect(holdText({ reason: "paused" }, "bot", "UTC", now)).toBe("this bot is paused");
    expect(holdText({ reason: "app-cap", credits: 1, period: "month", resetsAt: null }, "channel", "UTC", now)).toBe("the app's monthly usage cap (1 credit) is reached");
  });

  it("records a due run as skipped instead of queueing it behind a capped bot, and health counts the streak", async () => {
    let held: RunHold | null = cap;
    const { store, host, engine } = await setup(() => held);
    const { automation } = await store.create({ name: "Hourly", instructions: "Check.", chat, schedule: { kind: "cron", expression: "0 * * * *" }, timeZone: "UTC" }, roster, "user", host.now());
    await engine.start();
    host.advance(3_600_000); await engine.tick(); await settle();
    host.advance(3_600_000); await engine.tick(); await settle();
    expect(host.sent).toHaveLength(0);
    expect(store.runs.map((run) => run.status)).toEqual(["skipped", "skipped"]);
    expect(store.runs[0]).toMatchObject({ hold: cap, detail: expect.stringMatching(/^This bot's daily usage cap \(500 credits\) is reached\. Runs start again/) });
    expect(engine.pendingFor(automation.id)).toBe(0);
    const snapshot = engine.snapshot({ webhookBase: null, webhookProblem: null });
    expect(heldSummary(snapshot.runs, "UTC", host.now())).toMatch(/^Skipped 2 runs: this bot's daily usage cap \(500 credits\) is reached\. Runs start again/);
    const health = healthReport(snapshot).automations[0]!;
    expect(health.level).toBe("warning");
    expect(health.lines.join(" ")).toContain("Skipped 2 runs");
    // The cap resets: the next run goes, and the streak ends.
    held = null;
    host.advance(DAY); await engine.tick(); await settle();
    expect(host.sent).toHaveLength(1);
    expect(heldSummary(store.runs, "UTC", host.now())).toBeNull();
    engine.close();
  });

  it("skips a queued run whose bot became capped while it waited", async () => {
    let held: RunHold | null = null;
    const { store, host, engine } = await setup(() => held);
    const { automation } = await store.create({ name: "Now", instructions: "Go.", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC", overlap: "queue" }, roster, "user", host.now());
    host.busy.add(nova.conversationId);
    await engine.fire(automation, "manual", host.now()); await settle();
    expect(store.runs[0]!.status).toBe("queued");
    held = { reason: "paused" };
    host.busy.clear();
    await engine.runEnded(nova.conversationId, "someone-else", "complete"); await settle();
    expect(store.runs[0]).toMatchObject({ status: "skipped", detail: "This bot is paused." });
    expect(host.sent).toHaveLength(0);
    engine.close();
  });

  it("reports a run the run scheduler queued behind a cap as skipped by the cap, and withdraws it", async () => {
    const { store, host, engine } = await setup();
    const { automation } = await store.create({ name: "Daily", instructions: "Brief.", chat, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" }, roster, "user", host.now());
    // The scheduler kept the message (queue reason "cap"): the send adds no run.
    host.send = vi.fn(async () => ({ id: nova.conversationId, runs: [] }) as unknown as Conversation);
    const withdrawn: string[] = [];
    Object.assign(host, { withdrawHeld: vi.fn(async (conversationId: string) => { withdrawn.push(conversationId); return cap; }) });
    await engine.fire(automation, "manual", host.now()); await settle();
    expect(withdrawn).toEqual([nova.conversationId]);
    expect(store.runs[0]).toMatchObject({ status: "skipped", hold: cap, detail: expect.stringMatching(/^This bot's daily usage cap \(500 credits\) is reached/) });
    expect(heldSummary(store.runs, "UTC", host.now())).toMatch(/^Skipped 1 run: /);
    engine.close();
  });
});

describe("app-event accounts (A-1082)", () => {
  const tools = (suffix = "") => [{ name: `github_list_issues${suffix}`, description: "List issues", schema: {}, readOnly: true }];
  const session = (connectionId: string, label: string, suffix: string, answer: string): CrewConnectorSession => ({
    id: "github", name: "GitHub", account: { connectionId, label },
    session: { tools: tools(suffix), call: vi.fn(async () => answer), close: vi.fn(async () => {}) },
  });

  it("picks the chosen account, else the first", () => {
    const sessions = [session("a", "Work", "", "A"), session("b", "Personal", "__personal", "B")];
    expect(chosenSession(sessions, { connectorId: "github" })?.account?.label).toBe("Work");
    expect(chosenSession(sessions, { connectorId: "github", connectionId: "b" })?.account?.label).toBe("Personal");
    expect(chosenSession(sessions, { connectorId: "github", connectionId: "gone" })).toBeUndefined();
  });

  it("lists every account of a connector once and polls the chosen one under its own tool name", async () => {
    const store = new AutomationStore(memoryFiles());
    await store.load();
    const host = fakeHost(roster);
    const engine = new AutomationEngine(store, host);
    const work = session("a", "Work", "", "work issues"), personal = session("b", "Personal", "__personal", "personal issues");
    const poller = new AppEventPoller(store, engine, { now: host.now, roster: host.roster, changed: () => {}, connectorSessions: async () => [work, personal] });
    expect(await poller.sources(chat)).toEqual([{ connectorId: "github", connectorName: "GitHub", tools: [{ name: "github_list_issues", description: "List issues" }],
      accounts: [{ connectionId: "a", label: "Work" }, { connectionId: "b", label: "Personal" }] }]);
    const { automation } = await store.create({ kind: "app", name: "Issues", instructions: "Triage.", chat, timeZone: "UTC",
      app: { connectorId: "github", tool: "github_list_issues", connectionId: "b", accountLabel: "Personal" } }, roster, "user", host.now());
    expect(automation.app).toMatchObject({ connectionId: "b", accountLabel: "Personal" });
    expect(await poller.poll(automation)).toBe("baseline");
    expect(personal.session.call).toHaveBeenCalledWith("github_list_issues__personal", {}, expect.anything(), expect.anything());
    expect(work.session.call).not.toHaveBeenCalled();
    // Back to automatic: null clears the choice.
    const { automation: cleared } = await store.update(automation.id, { app: { connectorId: "github", tool: "github_list_issues", connectionId: null } }, roster, host.now());
    expect(cleared.app?.connectionId).toBeUndefined();
    engine.close();
  });

  it("asks the user to reconnect when the chosen account is gone", async () => {
    const store = new AutomationStore(memoryFiles());
    await store.load();
    const host = fakeHost(roster);
    const engine = new AutomationEngine(store, host);
    const poller = new AppEventPoller(store, engine, { now: host.now, roster: host.roster, changed: () => {}, connectorSessions: async () => [session("a", "Work", "", "x")] });
    const { automation } = await store.create({ kind: "app", name: "Issues", instructions: "Triage.", chat, timeZone: "UTC",
      app: { connectorId: "github", tool: "github_list_issues", connectionId: "b", accountLabel: "Personal" } }, roster, "user", host.now());
    await expect(poller.poll(automation)).rejects.toThrow(/account "Personal" this automation checks is not available/);
    expect(automation.needs?.reason).toBe("reconnect");
    engine.close();
  });
});
