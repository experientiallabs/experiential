/**
 * Pure helpers of the Automations page and its chat cards: sentences, status words, filters and
 * tool-result parsing. No React, no IPC.
 */
import type { CrewBot, CrewChannel, CrewChat, CrewRoster } from "../../../shared.js";
import type { Automation, AutomationRun, AutomationsSnapshot, GoalRun, GoalStatus, NeedsReason, RunCause, RunStatus, WebhookCall } from "../../../main/crew/automations/types.js";
import { RESULT_KEYS } from "../../../main/crew/automations/types.js";
import { describeSchedule, formatInstant, nextOccurrence, wallClock } from "../../../main/crew/automations/schedule.js";
import { appEventSentence } from "../../../main/crew/automations/app-sentences.js";
import { currentLocale, t } from "../locales/use-locale.js";

export type Entry = AutomationsSnapshot["automations"][number];
const DAY = 24 * 60 * 60 * 1000;

export const chatKey = (chat: CrewChat) => `${chat.kind}:${chat.id}`;
export const sameChat = (a: CrewChat | null | undefined, b: CrewChat | null | undefined) => !!a && !!b && a.kind === b.kind && a.id === b.id;

export function recordOf(roster: CrewRoster, chat: CrewChat): CrewBot | CrewChannel | undefined {
  return chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.channels.find((channel) => channel.id === chat.id);
}
export function chatName(roster: CrewRoster, chat: CrewChat): string {
  return recordOf(roster, chat)?.name ?? t(chat.kind === "bot" ? "automations.removedBot" : "automations.removedChannel");
}
/** The bot whose model runs a chat's automations: the bot itself, or a channel's lead. */
export function runnerOf(roster: CrewRoster, chat: CrewChat): CrewBot | undefined {
  if (chat.kind === "bot") return roster.bots.find((bot) => bot.id === chat.id);
  const channel = roster.channels.find((entry) => entry.id === chat.id);
  return roster.bots.find((bot) => bot.id === channel?.leadId);
}
/** Every bot and channel, bots first: the choices of a "who does it" picker. */
export function chatChoices(roster: CrewRoster): { chat: CrewChat; name: string }[] {
  return [...roster.bots.filter((bot) => !bot.hidden).map((bot) => ({ chat: { kind: "bot" as const, id: bot.id }, name: bot.name })),
    ...roster.channels.map((channel) => ({ chat: { kind: "channel" as const, id: channel.id }, name: channel.name }))];
}

/**
 * B13: an app's answer reaches the model inside an untrusted-data fence; a screen shows the answer
 * alone. Removes every fence's opening line, its warning sentence and its closing tag (a preview
 * cut short keeps no closing tag).
 */
export function withoutFence(text: string): string {
  return text.replace(/<untrusted-data id="([0-9a-f]{12})" source="[^"]*">\n[^\n]*\n([\s\S]*?)(?:\n<\/untrusted-data id="\1">|$)/g, "$2");
}

/** The lines a trigger tool's result carries: `automation_id: <id>`, `wait_id`, `undo_token`, `action`. */
export interface ToolResult { automationId?: string; waitId?: string; undoToken?: string; action?: string; name?: string }
export function parseResult(output: string): ToolResult {
  const result: ToolResult = {};
  for (const line of output.split(/\r?\n/)) {
    // The automation's name may hold spaces; every other value is one word.
    const named = new RegExp(`^\\s*${RESULT_KEYS.name}:\\s*(.+?)\\s*$`).exec(line);
    if (named) { result.name = named[1]; continue; }
    const match = /^\s*([a-z_]+):\s*(\S+)\s*$/.exec(line);
    if (!match) continue;
    const [, key, value] = match;
    if (key === RESULT_KEYS.automation) result.automationId = value;
    else if (key === RESULT_KEYS.wait) result.waitId = value;
    else if (key === RESULT_KEYS.undo) result.undoToken = value;
    else if (key === "action") result.action = value!.toLowerCase();
  }
  return result;
}

export type CardAction = "created" | "updated" | "paused" | "resumed" | "ran";
/** What a `trigger` call did: the result's `action` line, else its first words, else its arguments. */
export function triggerAction(output: string, args: Record<string, unknown>): CardAction {
  const { action } = parseResult(output);
  const known: Record<string, CardAction> = { created: "created", create: "created", updated: "updated", update: "updated", paused: "paused", pause: "paused",
    resumed: "resumed", resume: "resumed", ran: "ran", run: "ran", run_now: "ran" };
  if (action && known[action]) return known[action];
  const head = output.trimStart().slice(0, 80).toLowerCase();
  if (/^(set up|created)/.test(head)) return "created";
  if (/^paused/.test(head)) return "paused";
  if (/^resumed/.test(head)) return "resumed";
  if (/^(ran|started)/.test(head)) return "ran";
  if (/^updated/.test(head)) return "updated";
  return typeof args.id === "string" && args.id ? "updated" : "created";
}

/** When it starts, before the comma: "Every day at 9 AM", "When its web address is called". */
export function triggerPhrase(automation: Automation, viewerZone: string): string {
  switch (automation.kind) {
    case "schedule": {
      if (!automation.schedule) return t("automations.trigger.schedule");
      const text = describeSchedule(automation.schedule, automation.timeZone);
      return automation.timeZone === viewerZone || automation.schedule.kind === "interval" ? text : t("automations.trigger.zone", { schedule: text, zone: automation.timeZone });
    }
    case "webhook": return automation.webhook?.eventTypes.length ? t("automations.trigger.webhookTypes", { types: listText(automation.webhook.eventTypes, "disjunction") }) : t("automations.trigger.webhook");
    case "app": return automation.app ? appEventSentence(automation.app) : t("automations.trigger.app");
    case "arrival": return t("automations.trigger.arrival", { count: automation.arrival?.idleHours ?? 4 });
    case "event": return t("automations.trigger.event", { name: automation.eventName ?? "" });
  }
}
/**
 * When it starts, in the viewer's own time zone only ("Every day at 4 AM" for a 9 AM UTC schedule
 * seen from UTC-5): a clock schedule is moved by the offset of its next run, a day that crosses
 * midnight moves with it. Cron keeps its own zone note.
 */
export function localTriggerPhrase(automation: Automation, viewerZone: string, now: number): string {
  const schedule = automation.kind === "schedule" ? automation.schedule : undefined;
  // A one-off today or tomorrow says so: "Once today at 5:42 PM".
  if (schedule?.kind === "once") {
    const day = (value: number) => { const wall = wallClock(value, viewerZone); return Date.UTC(wall.year, wall.month - 1, wall.day); };
    const offset = Math.round((day(schedule.at) - day(now)) / DAY);
    const time = new Intl.DateTimeFormat(currentLocale(), { timeZone: viewerZone, hour: "numeric", minute: "2-digit" }).format(schedule.at);
    if (offset === 0) return t("automations.trigger.onceToday", { time });
    if (offset === 1) return t("automations.trigger.onceTomorrow", { time });
  }
  if (!schedule || automation.timeZone === viewerZone || schedule.kind === "interval" || schedule.kind === "cron") return triggerPhrase(automation, viewerZone);
  if (schedule.kind === "once") return describeSchedule(schedule, viewerZone);
  const next = nextOccurrence(schedule, automation.timeZone, now);
  if (next === null) return triggerPhrase(automation, viewerZone);
  const there = wallClock(next, automation.timeZone), here = wallClock(next, viewerZone);
  const shift = Math.round((Date.UTC(here.year, here.month - 1, here.day) - Date.UTC(there.year, there.month - 1, there.day)) / 86_400_000);
  const time = `${String(here.hour).padStart(2, "0")}:${String(here.minute).padStart(2, "0")}`;
  const day = (value: number) => (value + shift + 7) % 7;
  switch (schedule.kind) {
    case "daily": return describeSchedule({ ...schedule, time }, viewerZone);
    case "weekdays": return describeSchedule(shift ? { kind: "weekly", time, days: [1, 2, 3, 4, 5].map(day) } : { ...schedule, time }, viewerZone);
    case "weekly": return describeSchedule({ ...schedule, time, days: schedule.days.map(day) }, viewerZone);
    case "monthly": return shift ? triggerPhrase(automation, viewerZone) : describeSchedule({ ...schedule, time }, viewerZone);
    case "yearly": return shift ? triggerPhrase(automation, viewerZone) : describeSchedule({ ...schedule, time }, viewerZone);
  }
}
/** "Every day at 9 AM, Scout: Morning inbox summary". */
export function sentence(automation: Automation, roster: CrewRoster, viewerZone: string): string {
  return t("automations.sentence", { trigger: triggerPhrase(automation, viewerZone), chat: chatName(roster, automation.chat), name: automation.name });
}

export type Status = "needs" | "paused" | "running" | "queued" | "on";
export function statusOf(entry: Entry): Status {
  if (entry.needs) return "needs";
  if (!entry.enabled) return "paused";
  if (entry.lastRun?.status === "running") return "running";
  if (entry.lastRun?.status === "queued" || entry.pending > 0) return "queued";
  return "on";
}
/** "Needs you", "Paused", "Running", "Queued", "Working". */
export const statusWord = (status: Status): string => t(`automations.status.${status}`);

const needsKeys: Record<NeedsReason, string> = {
  "sign-in": "automations.needs.signIn", credits: "automations.needs.credits", reconnect: "automations.needs.reconnect",
  approval: "automations.needs.approval", failing: "automations.needs.failing", "timed-out": "automations.needs.timedOut", "app-refused": "automations.needs.appRefused",
};
export function needsText(needs: NonNullable<Automation["needs"]>): string {
  const reason = t(needsKeys[needs.reason]);
  return needs.detail ? t("automations.needs.withDetail", { reason, detail: needs.detail }) : reason;
}
/** A list in the window's language: "a, b or c" / "a, b and c". */
export function listText(items: readonly string[], type: "conjunction" | "disjunction" = "conjunction"): string {
  try { return new Intl.ListFormat(currentLocale(), { type }).format(items); } catch { return items.join(", "); }
}
/** The row's second line: "Working · last ran today 9:00 AM · next: tomorrow 9:00 AM". */
export function statusLine(entry: Entry, timeZone: string, now: number): string {
  const status = statusOf(entry);
  if (status === "needs") return t("automations.line.needs", { reason: needsText(entry.needs!) });
  if (status === "paused") return statusWord("paused");
  const last = entry.lastRun?.startedAt ?? (entry.lastRun && entry.lastRun.status !== "queued" ? entry.lastRun.dueAt : undefined);
  const parts = [statusWord(status), last ? t("automations.line.lastRan", { time: formatInstant(last, timeZone, now) }) : t("automations.line.notYet")];
  if (entry.retryAt && entry.retryAt > now) parts.push(t("automations.line.retrying", { time: formatInstant(entry.retryAt, timeZone, now).replace(/^today /, "") }));
  else if (entry.nextAt) parts.push(t("automations.line.next", { time: formatInstant(entry.nextAt, timeZone, now) }));
  if (entry.pending > 1) parts.push(t("automations.line.waiting", { count: entry.pending }));
  return parts.join(" · ");
}

export interface Filter { query: string; chat: CrewChat | null }
/** A channel filter (a department) keeps the channel's automations and its members'. */
export function filterAutomations<T extends Automation>(list: readonly T[], filter: Filter, roster: CrewRoster): T[] {
  const query = filter.query.trim().toLowerCase();
  let keys: Set<string> | null = null;
  if (filter.chat) {
    keys = new Set([chatKey(filter.chat)]);
    const channel = filter.chat.kind === "channel" ? roster.channels.find((entry) => entry.id === filter.chat!.id) : undefined;
    for (const id of channel ? [channel.leadId, ...channel.memberIds] : []) keys.add(`bot:${id}`);
  }
  return list.filter((entry) => (!keys || keys.has(chatKey(entry.chat)))
    && (!query || `${entry.name} ${entry.instructions} ${chatName(roster, entry.chat)}`.toLowerCase().includes(query)));
}
/** Groups by bot or channel, in roster order; removed chats last. */
export function groupByChat<T extends Automation>(list: readonly T[], roster: CrewRoster): { chat: CrewChat; name: string; items: T[] }[] {
  const order = new Map(chatChoices(roster).map((choice, index) => [chatKey(choice.chat), index]));
  const groups = new Map<string, { chat: CrewChat; name: string; items: T[] }>();
  for (const entry of list) {
    const key = chatKey(entry.chat);
    if (!groups.has(key)) groups.set(key, { chat: entry.chat, name: chatName(roster, entry.chat), items: [] });
    groups.get(key)!.items.push(entry);
  }
  return [...groups.entries()].sort(([a], [b]) => (order.get(a) ?? 1e9) - (order.get(b) ?? 1e9)).map(([, group]) => group);
}

/** "Done", "Didn't finish", "Turned away"... */
export const runStatusWord = (status: RunStatus): string => t(`automations.run.${status}`);
const causeKey: Record<RunCause, string> = {
  schedule: "schedule", late: "schedule", webhook: "webhook", app: "app", manual: "manual", startup: "startup", retry: "retry",
  "check-back": "checkBack", wait: "wait", goal: "goal", arrival: "arrival", event: "event",
};
/** "by schedule", "by you": who started a run. */
export const byCause = (cause: RunCause): string => t(`automations.by.${causeKey[cause]}`);
/** "ran by schedule · today 9:00 AM". */
export const ranByCause = (cause: RunCause, time: string): string => t(`automations.ranBy.${causeKey[cause]}`, { time });
export const runOk = (run: AutomationRun) => run.status === "done";
export const runFailed = (run: AutomationRun) => run.status === "failed" || run.status === "limit" || run.status === "refused";
/** "Done: Drafted a follow-up for Ada." or "Skipped: the previous run was still working". */
export function runText(run: AutomationRun): string {
  const extra = run.status === "done" ? run.summary : run.detail;
  return extra ? t("automations.run.text", { status: runStatusWord(run.status), detail: extra }) : runStatusWord(run.status);
}

/** "3 of 4 runs OK this week", plus failures in a row. */
export function weekHealth(runs: readonly AutomationRun[], now: number): string | null {
  const week = runs.filter((run) => (run.startedAt ?? run.dueAt) > now - 7 * DAY && run.status !== "queued" && run.status !== "running");
  if (!week.length) return null;
  const ok = week.filter(runOk).length;
  let streak = 0;
  for (const run of [...runs].sort((a, b) => (b.startedAt ?? b.dueAt) - (a.startedAt ?? a.dueAt))) {
    if (run.status === "queued" || run.status === "running") continue;
    if (!runFailed(run)) break;
    streak += 1;
  }
  const health = t("automations.health.week", { ok, total: week.length });
  return streak > 1 ? `${health} · ${t("automations.health.streak", { count: streak })}` : health;
}

const callKeys: Record<WebhookCall["outcome"], string> = {
  accepted: "accepted", "bad-secret": "badSecret", "bad-signature": "badSignature", filtered: "filtered", duplicate: "duplicate",
  paused: "paused", "too-many": "tooMany", "too-large": "tooLarge", "bad-request": "badRequest",
};
export function callText(call: WebhookCall): string {
  if (call.outcome === "filtered" && call.eventType) return t("automations.call.filteredType", { type: call.eventType });
  return call.outcome === "accepted" && call.eventType ? t("automations.call.receivedType", { type: call.eventType }) : t(`automations.call.${callKeys[call.outcome]}`);
}

/** Strips Electron's invoke wrapper from a host error. */
export const problemText = (error: unknown) => ((error as Error)?.message ?? String(error)).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** "45 s", "3 min", "1 h 5 min". */
export function durationText(ms: number): string {
  const seconds = Math.max(0, Math.round(ms / 1000));
  if (seconds < 60) return t("automations.duration.seconds", { count: seconds });
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return t("automations.duration.minutes", { count: minutes });
  const hours = Math.floor(minutes / 60);
  return minutes % 60 ? t("automations.duration.hoursMinutes", { hours, minutes: minutes % 60 }) : t("automations.duration.hours", { hours });
}
export const creditsText = (credits: number) => t("automations.credits", { count: credits < 10 ? Math.round(credits * 10) / 10 : Math.round(credits) });

const goalStatusKeys: Record<GoalStatus, string> = { working: "autoChat.goalWorking", done: "autoChat.goalDone", stopped: "autoChat.goalStopped", limit: "autoChat.goalLimit", failed: "autoChat.goalFailed" };
/** "Working", "Done", "Hit its budget"... */
export const goalStatusWord = (status: GoalStatus): string => t(goalStatusKeys[status]);
/** "turn 3 of 20 · 41 credits of 200 · 12 min". */
export function goalProgress(goal: GoalRun, now: number): string {
  return t("automations.goalProgress", { turn: goal.turns, maxTurns: goal.budget.maxTurns, credits: creditsText(goal.credits), maxCredits: goal.budget.maxCredits,
    duration: durationText((goal.endedAt ?? now) - goal.startedAt) });
}
/** The goal whose turn this is. */
export const goalOfTurn = (goals: readonly GoalRun[], runId: string) => goals.find((goal) => goal.runIds.includes(runId));

/** Enabled automations due within `withinMs`: what low credits would stop. */
export function dueSoon(entries: readonly Entry[], now: number, withinMs = 24 * 3_600_000): Entry[] {
  return entries.filter((entry) => entry.enabled && entry.nextAt !== null && entry.nextAt <= now + withinMs);
}
/** "1.2 GB", "340 MB", "12 KB". */
export function bytesText(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6)} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}
/** Parses "key=value" lines; blank lines are skipped; a line without "=" is an error. */
export function parseArgs(text: string): Record<string, string> {
  const result: Record<string, string> = {};
  for (const [index, raw] of text.split(/\r?\n/).entries()) {
    const line = raw.trim();
    if (!line) continue;
    const at = line.indexOf("=");
    if (at < 1) throw new Error(t("automations.argsLine", { line: index + 1 }));
    result[line.slice(0, at).trim()] = line.slice(at + 1).trim();
  }
  return result;
}
export const argsText = (args: Record<string, string>) => Object.entries(args).map(([key, value]) => `${key}=${value}`).join("\n");

/**
 * GP-19: "'Morning brief' didn't finish" for a chat whose newest finished run failed or ran out of
 * time, until a newer line comes in there (`lastAt`, the row's newest line); null otherwise.
 */
export function failedRoutineNote(runs: readonly AutomationRun[], chat: CrewChat, lastAt: number | null): string | null {
  let newest: AutomationRun | undefined;
  for (const run of runs) if (run.endedAt !== undefined && sameChat(run.chat, chat) && run.status !== "skipped" && (!newest || run.endedAt > newest.endedAt!)) newest = run;
  if (!newest || (newest.status !== "failed" && newest.status !== "limit")) return null;
  if (lastAt !== null && lastAt > newest.endedAt!) return null;
  return t("automations.preview.failed", { name: newest.name });
}
