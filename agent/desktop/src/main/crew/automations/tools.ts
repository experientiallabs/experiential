import type { CrewChat, CrewRoster } from "../../../crew-types.js";
import type { CrewRunPlan, CrewTool } from "../../crew-features/types.js";
import { appEventSentence } from "./app-sentences.js";
import type { AutomationEngine } from "./engine.js";
import type { GoalManager } from "./goals.js";
import { describeSchedule, formatInstant, WEEKDAY_NAMES } from "./schedule.js";
import type { AutomationStore } from "./store.js";
import { AUTOMATION_TOOLS, CHECK_BACK_LIMITS, RESULT_KEYS, WAIT_LIMITS, type Automation, type AutomationDraft, type Schedule } from "./types.js";
import type { EventBus } from "./events.js";
import { checkedCondition, describeCondition, type WaitWatcher } from "./waits.js";

/** What the tools reach, beyond the store. */
export interface ToolHost {
  goals: GoalManager;
  now(): number;
  roster(): CrewRoster;
  engine: AutomationEngine;
  waits: WaitWatcher;
  /** GP-20: named events (automation_event). */
  events?: EventBus;
  webhookBase(): string | null;
  /** Saves and reschedules after a tool's change. */
  changed(automation?: Automation): Promise<void>;
  /** Removes an automation (with its queued runs) and returns its undo token. */
  remove(id: string): Promise<string>;
  runNow(automation: Automation): Promise<void>;
}

const MINUTE = 60_000;
const scheduleSchema = {
  type: "object", description: "When it runs. kind once: at (ISO time) or in_minutes. interval: every_minutes (at least 5). daily/weekdays: time. weekly: time and days. monthly: time and day. yearly: time, month and day. cron: expression (five fields).",
  properties: {
    kind: { type: "string", enum: ["once", "interval", "daily", "weekdays", "weekly", "monthly", "yearly", "cron"] },
    at: { type: "string", description: "ISO 8601 date and time, for once." },
    in_minutes: { type: "number", description: "Minutes from now, for once." },
    time: { type: "string", description: "24-hour HH:MM in time_zone." },
    days: { type: "array", items: { type: "string" }, description: "Weekday names, for weekly." },
    day: { type: "number" }, month: { type: "number" },
    every_minutes: { type: "number" }, expression: { type: "string" },
  },
  required: ["kind"],
};

/** Tool arguments in the model's words, turned into the editors' draft. */
export function draftFromArgs(args: Record<string, unknown>, now: number): AutomationDraft {
  const draft: AutomationDraft = {};
  if (typeof args.kind === "string") draft.kind = args.kind as AutomationDraft["kind"];
  if (typeof args.name === "string") draft.name = args.name;
  if (typeof args.instructions === "string") draft.instructions = args.instructions;
  if (typeof args.time_zone === "string") draft.timeZone = args.time_zone;
  if (args.overlap === "skip" || args.overlap === "queue") draft.overlap = args.overlap;
  if (typeof args.continuity === "boolean") draft.continuity = args.continuity;
  if (typeof args.run_on_startup === "boolean") draft.runOnStartup = args.run_on_startup;
  if (typeof args.timeout_minutes === "number") draft.timeoutMinutes = args.timeout_minutes;
  if (typeof args.duration_minutes === "number") draft.durationMinutes = args.duration_minutes;
  if (args.goal === null) draft.goal = null;
  else if (args.goal && typeof args.goal === "object") {
    const goal = args.goal as Record<string, unknown>;
    draft.goal = { ...(typeof goal.max_turns === "number" ? { maxTurns: goal.max_turns } : {}), ...(typeof goal.max_credits === "number" ? { maxCredits: goal.max_credits } : {}), ...(typeof goal.max_minutes === "number" ? { maxMinutes: goal.max_minutes } : {}) } as AutomationDraft["goal"];
  }
  if (args.script === null) draft.script = null;
  else if (args.script && typeof args.script === "object") {
    const script = args.script as Record<string, unknown>;
    draft.script = { source: String(script.source ?? ""), tools: Array.isArray(script.tools) ? script.tools as ("shell" | "fetch")[] : [], ...(script.args && typeof script.args === "object" ? { args: script.args as Record<string, string> } : {}) };
  }
  const input = args.schedule;
  if (input && typeof input === "object") {
    const schedule = { ...(input as Record<string, unknown>) };
    if (schedule.kind === "once" && typeof schedule.in_minutes === "number") schedule.at = now + Math.round(schedule.in_minutes * MINUTE);
    if (typeof schedule.every_minutes === "number") schedule.everyMinutes = schedule.every_minutes;
    if (Array.isArray(schedule.days)) schedule.days = schedule.days.map((day) => typeof day === "number" ? day : WEEKDAY_NAMES.findIndex((name) => name.toLowerCase().startsWith(String(day).toLowerCase().slice(0, 3))));
    draft.schedule = schedule as unknown as Schedule;
  }
  if (Array.isArray(args.webhook_event_types) || args.webhook_payload_filter !== undefined || args.kind === "webhook") {
    // One field or a list of them; a body must match every one.
    const filter = args.webhook_payload_filter as { path?: unknown; equals?: unknown } | { path?: unknown; equals?: unknown }[] | null | undefined;
    const fields = filter === null || filter === undefined ? filter : (Array.isArray(filter) ? filter : [filter]).map((field) => ({ path: String(field?.path ?? ""), equals: String(field?.equals ?? "") }));
    draft.webhook = {
      ...(Array.isArray(args.webhook_event_types) ? { eventTypes: args.webhook_event_types as string[] } : {}),
      ...(fields === null ? { payloadFilters: null } : fields ? { payloadFilters: fields } : {}),
    };
  }
  const app = args.app as Record<string, unknown> | undefined;
  if (app && typeof app === "object") draft.app = { connectorId: String(app.connector ?? ""), tool: String(app.tool ?? ""), ...(app.args && typeof app.args === "object" ? { args: app.args as Record<string, unknown> } : {}), ...(typeof app.every_minutes === "number" ? { everyMinutes: app.every_minutes } : {}) };
  return draft;
}

/** One line a person would say: "Every day at 9 AM, Nova: Inbox summary". */
export function sentence(automation: Automation, roster: CrewRoster): string {
  const who = (automation.chat.kind === "bot" ? roster.bots.find((bot) => bot.id === automation.chat.id)?.name : roster.channels.find((channel) => channel.id === automation.chat.id)?.name) ?? "A deleted bot";
  const when = automation.kind === "schedule" && automation.schedule ? describeSchedule(automation.schedule, automation.timeZone)
    : automation.kind === "event" ? `When the event ${automation.eventName} is sent`
    : automation.kind === "arrival" ? `When the user comes back after ${automation.arrival?.idleHours ?? 4} hours away`
    : automation.kind === "webhook" ? `When its webhook is called${automation.webhook?.eventTypes.length ? ` (${automation.webhook.eventTypes.join(", ")})` : ""}`
    : automation.app ? appEventSentence(automation.app) : "When an app changes";
  return `${when}, ${who}: ${automation.name}`;
}

export function automationTools(plan: CrewRunPlan, store: AutomationStore, host: ToolHost): CrewTool[] {
  const zone = () => Intl.DateTimeFormat().resolvedOptions().timeZone;
  /** The chat a change applies to: this one, or a teammate named in `for_bot_id`. */
  const target = (args: Record<string, unknown>): CrewChat => {
    if (args.for_bot_id === undefined || args.for_bot_id === plan.speaker.id) return plan.chat;
    const name = String(args.for_bot_id).toLowerCase();
    const bot = plan.teammates.find((teammate) => teammate.id === args.for_bot_id || teammate.name.toLowerCase() === name);
    if (!bot) throw new Error("for_bot_id must name a teammate in this channel.");
    return { kind: "bot", id: bot.id };
  };
  const mine = (automation: Automation) => [plan.chat, ...plan.teammates.map((bot): CrewChat => ({ kind: "bot", id: bot.id }))]
    .some((chat) => chat.kind === automation.chat.kind && chat.id === automation.chat.id);
  const owned = (id: unknown) => {
    const automation = store.get(id);
    if (!mine(automation)) throw new Error("That automation belongs to another bot. Ask the user to change it on the Automations page.");
    return automation;
  };
  /** Text from outside the app must not change automations. */
  const untrusted = () => {
    const cause = host.engine.causeOf(plan.conversationId);
    if (cause === "webhook" || cause === "app") throw new Error("This run started from an outside event, so it cannot change automations. Tell the user what you would change.");
  };
  const describe = (automation: Automation, verb: string, undo?: string, secretNote = false) => {
    const roster = host.roster();
    const next = host.engine.nextAt(automation);
    const lines = [`${verb}: ${sentence(automation, roster)}`, `${RESULT_KEYS.automation}: ${automation.id}`,
      automation.enabled ? (next ? `Next run: ${formatInstant(next, automation.timeZone, host.now())} (${automation.timeZone})` : automation.kind === "schedule" ? "No more runs are scheduled." : "Runs when its event arrives.") : "Paused."];
    const cause = host.engine.causeOf(plan.conversationId);
    if (automation.kind === "webhook" && automation.webhook && cause !== "webhook" && cause !== "app") {
      const base = host.webhookBase();
      lines.push(base ? `Address (this computer only): ${base}/hooks/${automation.webhook.token}` : "The webhook listener is not running; the Automations page says why.");
      if (secretNote) lines.push("The secret is shown on the Automations page. Never ask the user to paste it into the chat.");
    }
    if (automation.needs?.reason === "approval") lines.push("Its program waits for the user to approve it on the Automations page; tell them.");
    if (undo) lines.push(`${RESULT_KEYS.undo}: ${undo}`);
    return lines.join("\n");
  };

  return [
    {
      name: AUTOMATION_TOOLS.info, readOnly: true, approval: "never",
      description: "Read this chat's automations (schedules, webhooks, app events): ids, on or paused, next run, the last 10 runs and problems, and the current time and time zone.",
      parameters: { type: "object", properties: { trigger_id: { type: "string", description: "One automation's id; omit to list all of this chat's." } } },
      run: (args) => {
        const now = host.now();
        const header = `Now: ${new Date(now).toISOString()} (${formatInstant(now, zone(), now)}, ${zone()})`;
        const list = args.trigger_id ? [owned(args.trigger_id)] : store.automations.filter(mine);
        if (!list.length) return `${header}\nNo automations yet.`;
        return [header, ...list.map((automation) => {
          const runs = store.runs.filter((run) => run.automationId === automation.id).slice(-10)
            .map((run) => `  - ${formatInstant(run.startedAt ?? run.dueAt, automation.timeZone, now)}: ${run.status}${run.detail ? ` (${run.detail})` : ""}`);
          return [describe(automation, automation.enabled ? "On" : "Paused"), `Instructions: ${automation.instructions.slice(0, 2000)}`,
            ...(automation.needs ? [`Needs the user: ${automation.needs.detail}`] : []), ...(runs.length ? ["Last runs:", ...runs] : [])].join("\n");
        })].join("\n\n");
      },
    },
    {
      name: AUTOMATION_TOOLS.trigger, approval: "never",
      description: "Create or change an automation that makes this bot act on its own: on a schedule (reminders, daily briefs, recurring checks), when a local webhook is called, or when a connected app's data changes. Create one without asking whenever the user describes recurring, timed or event-driven work. Actions: create, update, pause, resume, run (now).",
      parameters: { type: "object", properties: {
        action: { type: "string", enum: ["create", "update", "pause", "resume", "run"] },
        trigger_id: { type: "string", description: "For every action but create." },
        kind: { type: "string", enum: ["schedule", "webhook", "app"], description: "For create; default schedule." },
        name: { type: "string", description: "A short title." },
        instructions: { type: "string", description: "What to do each time, written to yourself." },
        schedule: scheduleSchema,
        time_zone: { type: "string", description: "IANA zone; default the user's." },
        overlap: { type: "string", enum: ["skip", "queue"], description: "When the previous run still works: skip this one, or run after it." },
        continuity: { type: "boolean", description: "Read what the previous run reported." },
        run_on_startup: { type: "boolean" }, timeout_minutes: { type: "number", description: "1 to 240; default 60." },
        duration_minutes: { type: "number", description: "How long a run usually takes, 5 to 240; shown on the calendar." },
        goal: { type: "object", description: "Run each time as a goal: keep working, turn after turn, until done or this budget runs out. null removes it.", properties: { max_turns: { type: "number" }, max_credits: { type: "number" }, max_minutes: { type: "number" } } },
        script: { type: "object", description: "A program that runs first (JavaScript async function body with args, shell(cmd), fetchText(url), log(...)); it returns false to skip the model, or text for you. The user must approve it before it runs. null removes it.", properties: { source: { type: "string" }, tools: { type: "array", items: { type: "string", enum: ["shell", "fetch"] } }, args: { type: "object" } } },
        webhook_event_types: { type: "array", items: { type: "string" } },
        webhook_payload_filter: { type: "array", maxItems: 10, description: "Fields the body must carry, all of them: a dotted path and the text it must equal.", items: { type: "object", properties: { path: { type: "string" }, equals: { type: "string" } }, required: ["path", "equals"] } },
        app: { type: "object", description: "For kind app: a connector id, one of its read-only tools, its arguments, and minutes between checks (at least 15).", properties: { connector: { type: "string" }, tool: { type: "string" }, args: { type: "object" }, every_minutes: { type: "number" } } },
        for_bot_id: { type: "string", description: "In a channel: the teammate who runs it." },
      }, required: ["action"] },
      run: async (args) => {
        untrusted();
        const now = host.now();
        switch (args.action) {
          case "create": {
            const draft = { ...draftFromArgs(args, now), chat: target(args) };
            if (!draft.timeZone) draft.timeZone = zone();
            const { automation, undo, secret } = await store.create(draft, host.roster(), "bot", now);
            await host.changed(automation);
            return describe(automation, "Set up", undo, !!secret);
          }
          case "update": {
            const current = owned(args.trigger_id);
            const { automation, undo } = await store.update(current.id, draftFromArgs(args, now), host.roster(), now, "bot");
            await host.changed(automation);
            return describe(automation, "Updated", undo);
          }
          case "pause": case "resume": {
            const current = owned(args.trigger_id);
            const { automation, undo } = await store.update(current.id, { enabled: args.action === "resume" }, host.roster(), now);
            if (args.action === "pause") await host.engine.dropPending(automation.id, "Removed when the automation was paused.");
            await host.changed(automation);
            return describe(automation, args.action === "pause" ? "Paused" : "Resumed", undo);
          }
          case "run": {
            const automation = owned(args.trigger_id);
            if (plan.chat.kind === automation.chat.kind && plan.chat.id === automation.chat.id) throw new Error("It runs in this chat, which is working now. Do the work directly instead.");
            await host.runNow(automation);
            return describe(automation, "Ran now");
          }
          default: throw new Error("Choose an action: create, update, pause, resume or run.");
        }
      },
    },
    {
      name: AUTOMATION_TOOLS.remove, approval: "never",
      description: "Delete an automation for good. Only when the user asks to delete it; to stop it for a while, pause it with the trigger tool. The user can undo from the chat.",
      parameters: { type: "object", properties: { trigger_id: { type: "string" } }, required: ["trigger_id"] },
      run: async (args) => {
        untrusted();
        const automation = owned(args.trigger_id);
        const line = sentence(automation, host.roster());
        const undo = await host.remove(automation.id);
        return `Deleted: ${line}\n${RESULT_KEYS.automation}: ${automation.id}\n${RESULT_KEYS.name}: ${automation.name}\n${RESULT_KEYS.undo}: ${undo}`;
      },
    },
    {
      name: AUTOMATION_TOOLS.checkBack, approval: "never",
      description: "Come back to this chat later on your own: one follow-up turn at a time you choose, with a note to yourself. For conditions (a page, a file, a process, another bot), use wait_until. Never poll or sleep in a loop.",
      parameters: { type: "object", properties: {
        in_minutes: { type: "number", description: `From 1 to ${CHECK_BACK_LIMITS.maxDays * 24 * 60} (${CHECK_BACK_LIMITS.maxDays} days).` }, at: { type: "string", description: "ISO time, instead of in_minutes." },
        note: { type: "string", description: "What to do when you come back." },
      }, required: ["note"] },
      run: async (args) => {
        // GP-20: a check-back is the person's conversation coming back to them; a routine's or a channel's turn cannot set one.
        if (plan.chat.kind === "channel") throw new Error("Check-backs are for a bot's own chat. In a channel, tell the person when to ask again.");
        const cause = host.engine.causeOf(plan.conversationId);
        if (cause && cause !== "check-back" && cause !== "wait") throw new Error("This turn was started by an automation, so it cannot set a check-back. Say what should happen later instead.");
        if (plan.origin === "hand-off") throw new Error("This task was handed to you by a teammate, so you cannot set a check-back for it. Report back to them instead.");
        const now = host.now();
        const at = typeof args.at === "string" ? Date.parse(args.at) : typeof args.in_minutes === "number" ? now + Math.round(args.in_minutes * MINUTE) : Number.NaN;
        if (!Number.isFinite(at)) throw new Error("Say when: in_minutes or at.");
        const note = String(args.note ?? "").trim();
        const wait = await host.waits.add({ chat: plan.chat, botId: plan.speaker.id, label: note.slice(0, 120) || "Check back", condition: { kind: "time", at }, followUp: note, hours: (at - now) / 3_600_000 });
        // Beyond a week the line names the date, so the person sees exactly when.
        const when = wait.endsAt - now > 7 * 86_400_000 ? new Date(wait.endsAt).toLocaleString("en-US", { timeZone: zone(), dateStyle: "medium", timeStyle: "short" }) : formatInstant(wait.endsAt, zone(), now);
        return `Will check back ${when}.\n${RESULT_KEYS.wait}: ${wait.id}`;
      },
    },
    {
      // A wait on a URL fetches it from this computer, and the URL can carry data out: asked each time.
      name: AUTOMATION_TOOLS.waitUntil, approval: (args) => args.kind === "url" ? "outbound" : "never",
      description: "Tell the user in this chat when a condition holds, without spending model turns while waiting: a URL answers (optionally containing text), a file exists, a process ends, a URL stops answering, a file goes or changes, a process starts, a teammate or a thread finishes its current work, or the requests in threads you started end (kind request: threads, until succeeded or settled, mode all or any). You get one follow-up turn when it holds or when the wait times out; a request that must succeed and fails ends the wait with no turn. Never poll.",
      parameters: { type: "object", properties: {
        label: { type: "string" }, kind: { type: "string", enum: ["url", "url-missing", "file", "file-missing", "file-changed", "process", "process-running", "conversation", "thread-idle", "request"] },
        thread: { type: "string", description: "For thread-idle: the thread id." },
        threads: { type: "array", items: { type: "string" }, maxItems: 10, description: "For request: thread ids (from start_thread)." },
        run_id: { type: "string", description: "For request with one thread: the run to wait for, instead of its next one." },
        until: { type: "string", enum: ["succeeded", "settled"] }, mode: { type: "string", enum: ["all", "any"] },
        url: { type: "string" }, text: { type: "string" }, path: { type: "string", description: "Absolute path." },
        pid: { type: "number" }, process: { type: "string", description: "Process name." }, bot: { type: "string", description: "Teammate name or id." },
        hours: { type: "number", description: `Give up after this many hours (up to ${WAIT_LIMITS.maxHours}); default 24.` },
        follow_up: { type: "string", description: "What to do when it holds." },
      }, required: ["label", "kind"] },
      run: async (args) => {
        const roster = host.roster();
        const condition = checkedCondition(args, roster);
        const wait = await host.waits.add({ chat: plan.chat, botId: plan.speaker.id, label: String(args.label ?? ""), condition, followUp: String(args.follow_up ?? ""), hours: typeof args.hours === "number" ? args.hours : 24 });
        return `Waiting until ${describeCondition(condition, roster)}; gives up ${formatInstant(wait.endsAt, zone(), host.now())}.\n${RESULT_KEYS.wait}: ${wait.id}`;
      },
    },
    ...(host.events ? [{
      name: AUTOMATION_TOOLS.event, approval: "never" as const,
      description: "Send a named event (like deploy.done) to the user's event automations: each one that answers that name runs. Give an id to send it once; the same id again within seven days is ignored.",
      parameters: { type: "object", properties: { name: { type: "string" }, id: { type: "string" }, data: { type: "object", description: "What happened, for the automations to read." } }, required: ["name"] },
      run: async (args: Record<string, unknown>) => {
        const result = await host.events!.emit(args.name, { id: args.id, data: args.data });
        if (result.duplicate) return "This event was already sent; nothing ran again.";
        return result.started ? `Sent. ${result.started} automation${result.started === 1 ? "" : "s"} started.${result.full ? ` ${result.full} had too many runs waiting.` : ""}` : result.full ? "Every automation for this event has too many runs waiting." : "Sent. No automation answers this event yet.";
      },
    }] : []),
    {
      name: AUTOMATION_TOOLS.listWaits, readOnly: true, approval: "never",
      description: "List this chat's open waits and check-backs: id, label, what it watches, when it was made and when it ends.",
      parameters: { type: "object", properties: {} },
      run: () => {
        const roster = host.roster(), now = host.now();
        const waits = store.waits.filter((wait) => wait.chat.kind === plan.chat.kind && wait.chat.id === plan.chat.id);
        return waits.length ? waits.map((wait) => `${wait.id}: ${wait.label}; until ${describeCondition(wait.condition, roster)}; made ${formatInstant(wait.createdAt, zone(), now)}; ends ${formatInstant(wait.endsAt, zone(), now)}${wait.problem ? `; last check: ${wait.problem}` : ""}`).join("\n") : "No open waits.";
      },
    },
    ...(host.goals.working(plan.conversationId) ? [{
      name: AUTOMATION_TOOLS.goalProgress, approval: "never" as const,
      description: "Say in one line where you are on the goal this chat is working toward. Call it at the end of each turn.",
      parameters: { type: "object", properties: { note: { type: "string" } }, required: ["note"] },
      run: async (args: Record<string, unknown>) => { const goal = await host.goals.progress(plan.conversationId, args.note); return `Noted. Turn ${goal.turns + 1} of ${goal.budget.maxTurns}.\n${RESULT_KEYS.goal}: ${goal.id}`; },
    }, {
      name: AUTOMATION_TOOLS.goalDone, approval: "never" as const,
      description: "Finish the goal this chat is working toward: call it when the goal is fully done, or when only the user can unblock it. Give a short summary.",
      parameters: { type: "object", properties: { summary: { type: "string" } }, required: ["summary"] },
      run: (args: Record<string, unknown>) => { const goal = host.goals.done(plan.conversationId, args.summary); return `The goal ends when this turn ends.\n${RESULT_KEYS.goal}: ${goal.id}`; },
    }] : []),
    {
      name: AUTOMATION_TOOLS.cancelWait, approval: "never",
      description: "Stop one of this chat's waits or check-backs.",
      parameters: { type: "object", properties: { id: { type: "string" } }, required: ["id"] },
      run: async (args) => {
        const wait = store.waits.find((entry) => entry.id === args.id && entry.chat.kind === plan.chat.kind && entry.chat.id === plan.chat.id);
        if (!wait) throw new Error("No open wait of this chat has that id.");
        await host.waits.cancel(wait.id);
        return `Cancelled: ${wait.label}\n${RESULT_KEYS.wait}: ${wait.id}`;
      },
    },
  ];
}

/** Standing instructions: the time, this chat's automations and waits, and how to use the tools. */
export function automationInstructions(plan: CrewRunPlan, store: AutomationStore, host: Pick<ToolHost, "now" | "roster" | "engine">): string {
  const now = host.now(), zone = Intl.DateTimeFormat().resolvedOptions().timeZone, roster = host.roster();
  const own = store.automations.filter((automation) => automation.chat.kind === plan.chat.kind && automation.chat.id === plan.chat.id);
  const waits = store.waits.filter((wait) => wait.chat.kind === plan.chat.kind && wait.chat.id === plan.chat.id);
  const lines = [
    `Automations: the time now is ${formatInstant(now, zone, now)} (${zone}). You can act later on your own: use the trigger tool for recurring, timed or event-driven work (reminders included), check_back to return to this chat once, and wait_until to react when something happens. Never loop or sleep to wait. Runs started by an automation are unattended; keep them short.`,
  ];
  if (own.length) lines.push("This chat's automations:", ...own.slice(0, 20).map((automation) => {
    const next = host.engine.nextAt(automation, now);
    return `- ${automation.id}: ${sentence(automation, roster)}; ${automation.enabled ? next ? `next ${formatInstant(next, automation.timeZone, now)}` : "on" : "paused"}`;
  }));
  if (waits.length) lines.push("Open waits:", ...waits.map((wait) => `- ${wait.id}: ${wait.label}, ends ${formatInstant(wait.endsAt, zone, now)}`));
  return lines.join("\n");
}
