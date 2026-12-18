/**
 * Pure helpers of the Automations page and its chat cards: sentences, status words, filters and
 * tool-result parsing. No React, no IPC.
 */
import type { CrewBot, CrewChannel, CrewChat, CrewRoster } from "../../../shared.js";
import type { Automation, AutomationRun, AutomationsSnapshot, GoalRun, GoalStatus, NeedsReason, RunCause, RunStatus, WebhookCall } from "../../../main/crew/automations/types.js";
import { RESULT_KEYS } from "../../../main/crew/automations/types.js";
import { describeSchedule, formatInstant } from "../../../main/crew/automations/schedule.js";
import { appEventSentence } from "../../../main/crew/automations/app-sentences.js";

export type Entry = AutomationsSnapshot["automations"][number];
const DAY = 24 * 60 * 60 * 1000;

export const chatKey = (chat: CrewChat) => `${chat.kind}:${chat.id}`;
export const sameChat = (a: CrewChat | null | undefined, b: CrewChat | null | undefined) => !!a && !!b && a.kind === b.kind && a.id === b.id;

export function recordOf(roster: CrewRoster, chat: CrewChat): CrewBot | CrewChannel | undefined {
  return chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.channels.find((channel) => channel.id === chat.id);
}
export function chatName(roster: CrewRoster, chat: CrewChat): string {
  return recordOf(roster, chat)?.name ?? (chat.kind === "bot" ? "A removed bot" : "A removed channel");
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

/** The lines a trigger tool's result carries: `automation_id: <id>`, `wait_id`, `undo_token`, `action`. */
export interface ToolResult { automationId?: string; waitId?: string; undoToken?: string; action?: string }
export function parseResult(output: string): ToolResult {
  const result: ToolResult = {};
  for (const line of output.split(/\r?\n/)) {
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
      if (!automation.schedule) return "On a schedule";
      const text = describeSchedule(automation.schedule, automation.timeZone);
      return automation.timeZone === viewerZone || automation.schedule.kind === "interval" ? text : `${text} (${automation.timeZone})`;
    }
    case "webhook": return automation.webhook?.eventTypes.length ? `When its web address gets ${automation.webhook.eventTypes.join(" or ")}` : "When its web address is called";
    case "app": return automation.app ? appEventSentence(automation.app) : "When an app has something new";
  }
}
/** "Every day at 9 AM, Scout: Morning inbox summary". */
export function sentence(automation: Automation, roster: CrewRoster, viewerZone: string): string {
  return `${triggerPhrase(automation, viewerZone)}, ${chatName(roster, automation.chat)}: ${automation.name}`;
}

export type Status = "needs" | "paused" | "running" | "queued" | "on";
export function statusOf(entry: Entry): Status {
  if (entry.needs) return "needs";
  if (!entry.enabled) return "paused";
  if (entry.lastRun?.status === "running") return "running";
  if (entry.lastRun?.status === "queued" || entry.pending > 0) return "queued";
  return "on";
}
export const statusWord: Record<Status, string> = { needs: "Needs you", paused: "Paused", running: "Running", queued: "Queued", on: "Working" };

const needsWords: Record<NeedsReason, string> = {
  "sign-in": "It's signed out", credits: "It's out of credits", reconnect: "An app needs to be reconnected",
  approval: "It's waiting for your approval", failing: "It didn't finish the last few times",
};
export function needsText(needs: NonNullable<Automation["needs"]>): string {
  return needs.detail ? `${needsWords[needs.reason]}: ${needs.detail}` : needsWords[needs.reason];
}
/** The row's second line: "Working · last ran today 9:00 AM · next: tomorrow 9:00 AM". */
export function statusLine(entry: Entry, timeZone: string, now: number): string {
  const status = statusOf(entry);
  if (status === "needs") return `Needs you: ${needsText(entry.needs!)}`;
  if (status === "paused") return "Paused";
  const last = entry.lastRun?.startedAt ?? (entry.lastRun && entry.lastRun.status !== "queued" ? entry.lastRun.dueAt : undefined);
  const parts = [statusWord[status], last ? `last ran ${formatInstant(last, timeZone, now)}` : "hasn't run yet"];
  if (entry.retryAt && entry.retryAt > now) parts.push(`retrying at ${formatInstant(entry.retryAt, timeZone, now).replace(/^today /, "")}`);
  else if (entry.nextAt) parts.push(`next: ${formatInstant(entry.nextAt, timeZone, now)}`);
  if (entry.pending > 1) parts.push(`${entry.pending} waiting`);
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

export const runStatusWord: Record<RunStatus, string> = {
  queued: "Queued", running: "Running", done: "Done", failed: "Didn't finish", stopped: "Stopped", limit: "Hit its time limit",
  missed: "Missed", skipped: "Skipped", refused: "Turned away",
};
export const causeWord: Record<RunCause, string> = {
  schedule: "schedule", late: "schedule", webhook: "webhook", app: "app event", manual: "you", startup: "app start", retry: "retry",
  "check-back": "check-back", wait: "wait", goal: "goal",
};
export const runOk = (run: AutomationRun) => run.status === "done";
export const runFailed = (run: AutomationRun) => run.status === "failed" || run.status === "limit" || run.status === "refused";
/** "Done: Drafted a follow-up for Ada." or "Skipped: the previous run was still working". */
export function runText(run: AutomationRun): string {
  const extra = run.status === "done" ? run.summary : run.detail;
  return extra ? `${runStatusWord[run.status]}: ${extra}` : runStatusWord[run.status];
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
  return `${ok} of ${week.length} runs OK this week${streak > 1 ? ` · ${streak} failed in a row` : ""}`;
}

const callWords: Record<WebhookCall["outcome"], string> = {
  accepted: "Received", "bad-secret": "Wrong secret", "bad-signature": "Signature didn't match", filtered: "Skipped: it didn't match the filter",
  duplicate: "Already received, so it was skipped", paused: "Turned away: it was paused", "too-many": "Turned away: too many still waiting",
  "too-large": "Turned away: too large", "bad-request": "Turned away: it couldn't be read",
};
export function callText(call: WebhookCall): string {
  if (call.outcome === "filtered" && call.eventType) return `Skipped: it doesn't accept "${call.eventType}"`;
  return call.outcome === "accepted" && call.eventType ? `Received ${call.eventType}` : callWords[call.outcome];
}

/** The sidebar row's subtitle: the most telling recent fact, or null. */
export function sidebarPreview(snapshot: AutomationsSnapshot, now: number): string | null {
  const needs = snapshot.automations.find((entry) => entry.needs);
  if (needs) return `"${needs.name}" needs you`;
  const running = snapshot.automations.find((entry) => entry.lastRun?.status === "running");
  if (running) return `"${running.name}" is running`;
  const recent = snapshot.runs.filter((run) => run.endedAt && run.endedAt > now - DAY && run.cause !== "check-back" && run.cause !== "wait" && run.cause !== "goal")
    .sort((a, b) => b.endedAt! - a.endedAt!)[0];
  if (recent) {
    const verb = recent.status === "done" ? "finished" : recent.status === "missed" ? "didn't run on time" : recent.status === "stopped" ? "was stopped" : runFailed(recent) ? "didn't finish" : null;
    if (verb) return `"${recent.name}" ${verb}`;
  }
  const next = snapshot.automations.filter((entry) => entry.enabled && entry.nextAt).sort((a, b) => a.nextAt! - b.nextAt!)[0];
  return next ? `Next: ${formatInstant(next.nextAt!, snapshot.timeZone, now)}` : null;
}

/** Strips Electron's invoke wrapper from a host error. */
export const problemText = (error: unknown) => ((error as Error)?.message ?? String(error)).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** "45 s", "3 min", "1 h 5 min". */
export function durationText(ms: number): string {
  const seconds = Math.max(0, Math.round(ms / 1000));
  if (seconds < 60) return `${seconds} s`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  return `${Math.floor(minutes / 60)} h${minutes % 60 ? ` ${minutes % 60} min` : ""}`;
}
export const creditsText = (credits: number) => `${credits < 10 ? Math.round(credits * 10) / 10 : Math.round(credits)} ${credits === 1 ? "credit" : "credits"}`;

export const goalStatusWord: Record<GoalStatus, string> = { working: "Working", done: "Done", stopped: "Stopped", limit: "Hit its budget", failed: "Didn't finish" };
/** "turn 3 of 20 · 41 credits of 200 · 12 min". */
export function goalProgress(goal: GoalRun, now: number): string {
  return `turn ${goal.turns} of ${goal.budget.maxTurns} · ${creditsText(goal.credits)} of ${goal.budget.maxCredits} · ${durationText((goal.endedAt ?? now) - goal.startedAt)}`;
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
    if (at < 1) throw new Error(`Line ${index + 1} needs the shape key=value.`);
    result[line.slice(0, at).trim()] = line.slice(at + 1).trim();
  }
  return result;
}
export const argsText = (args: Record<string, string>) => Object.entries(args).map(([key, value]) => `${key}=${value}`).join("\n");
