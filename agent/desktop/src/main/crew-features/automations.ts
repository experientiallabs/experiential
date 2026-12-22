import { copyFile } from "node:fs/promises";
import { join } from "node:path";
import { AppEventPoller } from "../crew/automations/app-events.js";
import { ArrivalWatcher } from "../crew/automations/arrival.js";
import { EventBus } from "../crew/automations/events.js";
import { provideCrewSetup } from "../setup/crew-sinks.js";
import { AutomationEngine, conversationOf } from "../crew/automations/engine.js";
import { GoalManager } from "../crew/automations/goals.js";
import { healthReport } from "../crew/automations/health.js";
import { addAttachments, prepareRun, removeAttachment, removeOrphanAttachments } from "../crew/automations/prepare.js";
import { Reclaimer } from "../crew/automations/reclaim.js";
import { runScript } from "../crew/automations/script.js";
import { AutomationStore, plainBox } from "../crew/automations/store.js";
import { loadSystem, type AutomationSystem } from "../crew/automations/system.js";
import { automationInstructions, automationTools, type ToolHost } from "../crew/automations/tools.js";
import { AUTOMATION_EVENTS, AUTOMATIONS_FEATURE, type Automation, type AutomationDraft, type AutomationSettings, type AutomationsApi, type GoalBudget, type ReclaimMode } from "../crew/automations/types.js";
import { WaitWatcher } from "../crew/automations/waits.js";
import { WebhookListener } from "../crew/automations/webhooks.js";
import type { CrewChat } from "../../crew-types.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";
import { claimRunNotice, crewHoldFor, notifyCrew, runningShell } from "./shell/index.js";

/**
 * Test builds move the automations clock forward instead of waiting (`EXP_CODE_CREW_TEST_CLOCK=1`;
 * `EXP_CODE_CREW_TEST_CLOCK_OFFSET_MS` starts it ahead). Returns the moved clock.
 */
export interface AutomationsTestApi { testAdvanceClock(ms: number): Promise<number> }

interface Running {
  store: AutomationStore; engine: AutomationEngine; webhooks: WebhookListener; waits: WaitWatcher; apps: AppEventPoller; goals: GoalManager; reclaimer: Reclaimer;
  tools: ToolHost; system: AutomationSystem; offset: number;
  /** Reads unreadable files again; starts the work once they read. */
  recheck(): Promise<void>;
}
let running: Running | null = null;
let starting: Promise<Running> | null = null;

function state(): Running {
  if (!running) throw new Error("Automations are still starting. Try again in a moment.");
  return running;
}

async function start(ctx: CrewFeatureContext): Promise<Running> {
  const system = await loadSystem();
  const files = { readJson: ctx.readJson.bind(ctx), writeJson: ctx.writeJson.bind(ctx), copyAside: async (file: string) => {
    const name = `${file}.unreadable-${new Date().toISOString().replace(/[:.]/g, "-")}`;
    await copyFile(join(ctx.dataDir, file), join(ctx.dataDir, name));
    return name;
  } };
  const store = new AutomationStore(files, system.box ?? plainBox);
  await store.load();
  // A test build may start with the clock moved forward, as if the app had been closed that long.
  const offset = process.env.EXP_CODE_CREW_TEST_CLOCK === "1" ? Number(process.env.EXP_CODE_CREW_TEST_CLOCK_OFFSET_MS ?? 0) || 0 : 0;
  const self = { offset } as Running;
  const now = () => Date.now() + self.offset;
  const changed = () => ctx.emit(AUTOMATION_EVENTS.changed);
  const report = (problem: string) => ctx.emit("problem", problem);
  const roster = () => ctx.roster();
  // Unattended runs tell the person through Crew's one notification path (its rules, banner and feed);
  // the Automations page's switch turns routine notices off. Without the shell (tests), the system banner.
  const notifyRun = (title: string, body: string, chat: CrewChat, kind: "done" | "needs-you" | "failed" | "info" = "done") => {
    if (!store.settings.notify) return;
    if (runningShell()) notifyCrew({ kind, title, body: body || title, chat });
    else system.notify(title, body, () => ctx.emit("open-chat", chat));
  };
  const engine = new AutomationEngine(store, {
    now, roster, changed, report, send: (chat, prompt, model) => model ? ctx.send(chat, prompt, undefined, { model }) : ctx.send(chat, prompt),
    lastRun: (id) => { try { return ctx.app.conversation(id).runs.at(-1); } catch { return undefined; } }, stop: (id) => ctx.stop(id), working: (id) => ctx.working(id),
    notify: (title, body, chat, kind) => notifyRun(title, body, chat, kind),
    claimNotice: (runId) => { if (runningShell()) claimRunNotice(runId); },
    deliver: async (automation, run, reply) => {
      const roster = ctx.roster();
      const botId = automation.chat.kind === "bot" ? automation.chat.id : roster.channels.find((channel) => channel.id === automation.chat.id)?.leadId;
      if (!botId || !run.conversationId) return;
      await ctx.app.postInbox({ kind: "messaged", chat: automation.chat, conversationId: run.conversationId, botId, headline: `${automation.name}: ${reply.split("\n").find((line) => line.trim())!.trim()}`.slice(0, 200), text: reply });
    },
    keepAwake: (on) => system.keepAwake(on),
    // A test build can say it runs on battery (`EXP_CODE_CREW_TEST_BATTERY=1` with the test clock).
    onBattery: () => (process.env.EXP_CODE_CREW_TEST_CLOCK === "1" && process.env.EXP_CODE_CREW_TEST_BATTERY === "1") || system.onBattery(),
    // A-1124: a bot the Crew shell pauses or caps skips its due runs instead of piling them up.
    hold: (chat) => {
      const hold = crewHoldFor(chat);
      return hold ? { reason: hold.reason, ...(hold.cap ? { credits: hold.cap.credits, period: hold.cap.period, resetsAt: hold.cap.resetsAt } : {}) } : null;
    },
    withdrawHeld: async (conversationId, prompt) => {
      const item = ctx.app.queue.list().findLast((entry) => entry.conversationId === conversationId && entry.prompt === prompt);
      if (!item || (item.reason !== "cap" && item.reason !== "paused")) return null;
      await ctx.app.queue.cancel(item.id);
      // The shell's caps (P9) say which cap and when it resets; the queue reason alone when the shell has none.
      const hold = crewHoldFor({ kind: "bot", id: item.botId });
      if (hold) return { reason: hold.reason, ...(hold.cap ? { credits: hold.cap.credits, period: hold.cap.period, resetsAt: hold.cap.resetsAt } : {}) };
      return { reason: item.reason };
    },
    prepare: async (automation, run, conversationId) => prepareRun(ctx.dataDir, automation, run, (await ctx.workspace(conversationId)).path),
    startGoal: async (automation, run, prompt) => {
      await goals.start(automation.chat, automation.instructions, automation.goal, { automationId: automation.id, runId: run.id, prompt });
    },
  });
  const goals = new GoalManager(store, engine, { now, roster, changed, stop: (id) => ctx.stop(id),
    notify: (title, body, chat, kind) => notifyRun(title, body, chat, kind) });
  const reclaimer = new Reclaimer(store, { now, roster, changed, workspace: (id) => ctx.workspace(id), working: (id) => ctx.working(id) });
  const events = new EventBus(store, engine, now, changed);
  const webhooks = new WebhookListener(store, engine, now, changed, (automation) => conversationOf(roster(), automation.chat) !== null, events);
  const waits = new WaitWatcher(store, engine, { now, roster, working: (id) => ctx.working(id), changed, report, notify: (title, body, chat, kind) => notifyRun(title, body, chat, kind) });
  // GP-58: "When I arrive" routines run on the first return to the window after their hours away.
  const arrival = new ArrivalWatcher(store, engine, now);
  const apps = new AppEventPoller(store, engine, { now, roster, changed, connectorSessions: (id, signal) => ctx.connectorSessions(id, signal) });
  const afterChange = async () => { changed(); await engine.tick(); };
  const tools: ToolHost = {
    goals, now, roster, engine, waits, events, webhookBase: () => webhooks.base,
    changed: afterChange,
    remove: async (id) => {
      await engine.dropPending(id, "Removed when the automation was deleted.");
      const token = await store.remove(id);
      await afterChange();
      return token;
    },
    runNow: async (automation) => { await engine.fire(automation, "manual", now()); },
  };
  Object.assign(self, { store, engine, webhooks, waits, apps, tools, system, goals, reclaimer });
  // GP-20: unreadable files leave the page read-only; they are read again each minute, and work starts once they read.
  const begin = async () => {
    await goals.recover();
    reclaimer.start();
    // Files of automations deleted more than a day ago (past any undo) are removed.
    void removeOrphanAttachments(ctx.dataDir, new Set(store.automations.map((entry) => entry.id)), now() - 86_400_000).catch(() => {});
    await webhooks.start();
    await engine.start();
    await goals.resume();
    waits.start();
    apps.start();
    system.onWake(() => { void engine.tick(); void waits.tick(); void apps.tick(); });
    system.onPower(() => { void engine.tick(); });
    system.onFocus((focused) => { if (focused) void arrival.arrived().then((count) => { if (count) changed(); }, (error: Error) => report(`Automations: ${error.message}`)); else arrival.left(); });
  };
  self.recheck = async () => {
    if (!store.problem) return;
    await store.load();
    if (store.problem) return;
    clearInterval(recheckTimer);
    await begin();
    changed();
  };
  let recheckTimer: ReturnType<typeof setInterval> | undefined;
  if (!store.problem) await begin();
  else { recheckTimer = setInterval(() => void self.recheck().catch(() => {}), 60_000); recheckTimer.unref?.(); }
  return self;
}

const checkedChat = (value: unknown): CrewChat => {
  const chat = value as CrewChat | undefined;
  if (!chat || (chat.kind !== "bot" && chat.kind !== "channel") || typeof chat.id !== "string") throw new Error("Choose a bot or a channel.");
  return { kind: chat.kind, id: chat.id };
};
const checkedIds = (value: unknown): string[] => {
  if (!Array.isArray(value) || !value.every((id) => typeof id === "string")) throw new Error("Choose automations.");
  return value as string[];
};

export const automations = defineCrewFeature<AutomationsApi & AutomationsTestApi>({
  id: AUTOMATIONS_FEATURE,
  title: "Automations",
  async onReady(ctx) {
    starting ??= start(ctx);
    running = await starting;
    provideCrewSetup("automations", {
      // An imported automation always arrives paused: the person turns it on after reading it.
      addPaused: async (draft, { replace }) => {
        const { store } = state();
        const now = Date.now();
        const existing = replace ? store.automations.find((entry) => entry.name.toLowerCase() === (draft.name ?? "").toLowerCase()) : undefined;
        if (existing) await store.update(existing.id, { ...draft, enabled: false }, ctx.roster(), now);
        else await store.create({ ...draft, enabled: false }, ctx.roster(), "user", now);
        ctx.emit(AUTOMATION_EVENTS.changed);
      },
      list: () => state().store.automations.filter((entry) => entry.kind === "schedule").map((entry) => ({ name: entry.name, botId: entry.chat.kind === "bot" ? entry.chat.id : null,
        instructions: entry.instructions, ...(entry.schedule ? { schedule: entry.schedule } : {}), timeZone: entry.timeZone })),
    });
  },
  handlers: {
    snapshot: () => {
      const { engine, webhooks } = state();
      return engine.snapshot({ webhookBase: webhooks.base, webhookProblem: webhooks.problem });
    },
    save: async (ctx, id, draft) => {
      const { store, tools } = state();
      const now = tools.now();
      const result = id === null ? await store.create(draft as AutomationDraft, ctx.roster(), "user", now) : await store.update(String(id), draft as AutomationDraft, ctx.roster(), now);
      await tools.changed(result.automation);
      return result.automation;
    },
    setEnabled: async (ctx, id, enabled) => {
      if (typeof enabled !== "boolean") throw new Error("Invalid switch value.");
      const { store, engine, tools } = state();
      const { automation } = await store.update(String(id), { enabled }, ctx.roster(), tools.now());
      if (!enabled) await engine.dropPending(automation.id, "Removed when the automation was paused.");
      await tools.changed();
    },
    setAllEnabled: async (ctx, ids, enabled) => {
      if (typeof enabled !== "boolean") throw new Error("Invalid switch value.");
      const { store, engine, tools } = state();
      for (const id of checkedIds(ids)) {
        await store.update(id, { enabled }, ctx.roster(), tools.now());
        if (!enabled) await engine.dropPending(id, "Removed when the automation was paused.");
      }
      await tools.changed();
    },
    runNow: async (_ctx, id) => {
      const { store, engine, tools } = state();
      const automation = store.get(id);
      if (automation.needs) { delete automation.needs; automation.failures = 0; await store.saveAutomations(); }
      return engine.fire(automation, "manual", tools.now());
    },
    markSeen: async (_ctx, ids) => {
      const { store } = state();
      let changed = false;
      for (const id of checkedIds(ids)) { const run = store.runs.find((entry) => entry.id === id); if (run && !run.seen) { run.seen = true; changed = true; } }
      if (changed) { await store.saveRuns(); state().tools.changed(); }
    },
    syncNow: (_ctx, id) => {
      const { store, apps } = state();
      const automation = store.get(String(id));
      if (automation.kind !== "app") throw new Error("Only an app-event automation checks an app.");
      return apps.poll(automation);
    },
    remove: (_ctx, id) => state().tools.remove(String(id)),
    undo: async (_ctx, token) => { await state().store.undo(token); await state().tools.changed(); },
    rotateSecret: async (_ctx, id) => { const secret = await state().store.rotateSecret(String(id)); state().tools.changed(); return secret; },
    secret: (_ctx, id) => state().store.secret(String(id)),
    eventsSecret: () => state().store.eventsSecret(),
    testWebhook: (_ctx, id) => { const { store, webhooks } = state(); return webhooks.test(store.get(id)); },
    calls: (_ctx, id) => state().store.calls.filter((call) => call.automationId === id).reverse(),
    stopRun: (_ctx, id) => state().engine.stopRun(String(id)),
    cancelWait: async (_ctx, id) => { await state().waits.cancel(id); },
    setSettings: async (_ctx, value) => {
      const { store, webhooks, engine } = state();
      const input = (value ?? {}) as Partial<AutomationSettings>;
      const next: AutomationSettings = { ...store.settings };
      if (input.keepAwake !== undefined) { if (typeof input.keepAwake !== "boolean") throw new Error("Invalid switch value."); next.keepAwake = input.keepAwake; }
      if (input.notify !== undefined) { if (typeof input.notify !== "boolean") throw new Error("Invalid switch value."); next.notify = input.notify; }
      if (input.reclaim !== undefined) { if (!(["off", "report", "auto"] as ReclaimMode[]).includes(input.reclaim)) throw new Error("Choose off, report or automatically."); next.reclaim = input.reclaim; }
      if (input.reclaimIdleDays !== undefined) {
        if (!Number.isInteger(input.reclaimIdleDays) || input.reclaimIdleDays < 1 || input.reclaimIdleDays > 90) throw new Error("Idle days must be a whole number from 1 to 90.");
        next.reclaimIdleDays = input.reclaimIdleDays;
      }
      if (input.webhookPort !== undefined) {
        if (!Number.isInteger(input.webhookPort) || input.webhookPort < 1024 || input.webhookPort > 65535) throw new Error("Choose a port from 1024 to 65535.");
        next.webhookPort = input.webhookPort;
      }
      const portChanged = next.webhookPort !== store.settings.webhookPort;
      store.settings = next;
      await store.saveAutomations();
      if (portChanged) await webhooks.restart();
      await engine.tick();
      return store.settings;
    },
    appSources: (_ctx, chat) => state().apps.sources(checkedChat(chat)),
    dismissMissed: async () => { const { store, tools } = state(); store.missed = 0; await store.saveAutomations(); await tools.changed(); },
    startGoal: (_ctx, chat, goal, budget) => state().goals.start(checkedChat(chat), goal, (budget ?? undefined) as Partial<GoalBudget> | undefined),
    stopGoal: (_ctx, id) => state().goals.stop(id),
    dismissGoal: async (_ctx, id, dismissed) => {
      if (typeof dismissed !== "boolean") throw new Error("Invalid switch value.");
      await state().goals.dismiss(id, dismissed);
    },
    payload: (_ctx, runId) => state().engine.payload(String(runId)),
    approveScript: async (_ctx, id) => { const { store, tools } = state(); await store.approveScript(String(id), tools.now()); await tools.changed(); },
    testScript: async (ctx, id) => {
      const { store } = state();
      const automation = store.get(id);
      if (!automation.script) throw new Error("This automation has no program.");
      const conversationId = conversationOf(ctx.roster(), automation.chat);
      if (!conversationId) throw new Error("Its bot or channel no longer exists.");
      // The user asked for this run from the page, so it counts as their approval of this source.
      await store.approveScript(automation.id, Date.now());
      const result = await runScript(automation.script, (await ctx.workspace(conversationId)).path);
      return { output: result.output, run: result.run, ...(result.note ? { note: result.note } : {}) };
    },
    addAttachments: async (ctx, id) => {
      const { store, system, tools } = state();
      const automation = store.get(id);
      const paths = await system.chooseFiles(`Attach files to ${automation.name}`);
      if (!paths.length) return automation;
      automation.attachments = await addAttachments(ctx.dataDir, automation, paths);
      await store.saveAutomations();
      await tools.changed();
      return automation;
    },
    removeAttachment: async (ctx, id, name) => {
      const { store, tools } = state();
      const automation = store.get(id);
      automation.attachments = await removeAttachment(ctx.dataDir, automation, String(name));
      await store.saveAutomations();
      await tools.changed();
      return automation;
    },
    health: () => { const { engine, webhooks } = state(); return healthReport(engine.snapshot({ webhookBase: webhooks.base, webhookProblem: webhooks.problem })); },
    reclaimNow: (_ctx, remove) => state().reclaimer.run(remove === true ? true : undefined),
    testAdvanceClock: async (_ctx, ms) => {
      if (process.env.EXP_CODE_CREW_TEST_CLOCK !== "1") throw new Error("The test clock is off.");
      if (typeof ms !== "number" || !Number.isFinite(ms) || ms < 0) throw new Error("Move the clock forward.");
      const current = state();
      current.offset += ms;
      await current.recheck();
      await current.engine.tick();
      await current.waits.tick();
      await current.apps.tick();
      return Date.now() + current.offset;
    },
  },
  tools: (plan) => running && !running.store.problem ? automationTools(plan, running.store, running.tools) : [],
  instructions: (plan) => {
    if (!running || running.store.problem) return undefined;
    const reclaimed = running.reclaimer.noteFor(plan.chat);
    return [automationInstructions(plan, running.store, running.tools), reclaimed].filter(Boolean).join("\n");
  },
  onRunStart: (run) => { running?.engine.runStarted(run.conversationId, run.runId); },
  onRunEvents: (run, events) => { running?.engine.runEvents(run.conversationId, run.runId, events); },
  onRunEnd: async (run) => {
    await running?.engine.runEnded(run.conversationId, run.runId, run.status);
    await running?.waits.runEnded(run.conversationId, run.runId, run.status).catch(() => {});
    void running?.waits.tick();
  },
  async onRemoved(kind, record, ctx) {
    if (!running) return;
    const { store, engine } = running;
    const gone = (chat: CrewChat) => chat.kind === kind && chat.id === record.id;
    const removed: Automation[] = store.automations.filter((automation) => gone(automation.chat));
    for (const automation of removed) { await engine.dropPending(automation.id, "Its bot was removed."); await store.remove(automation.id); }
    const waits = store.waits.filter((wait) => gone(wait.chat) || wait.botId === record.id);
    if (waits.length) { store.waits = store.waits.filter((wait) => !waits.includes(wait)); await store.saveWaits(); }
    for (const goal of running.goals.workingFor(gone)) await running.goals.stop(goal.id).catch(() => {});
    if (removed.length || waits.length) ctx.emit(AUTOMATION_EVENTS.changed);
  },
});
