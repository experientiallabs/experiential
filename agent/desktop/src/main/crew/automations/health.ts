import { heldSummary } from "./holds.js";
import { formatInstant } from "./schedule.js";
import type { AutomationsSnapshot, AutomationHealth, HealthReport } from "./types.js";

const WEEK = 7 * 24 * 60 * 60_000;
const count = (value: number, word: string) => `${value} ${word}${value === 1 ? "" : "s"}`;

/** A plain account of how automations are doing, from the snapshot alone. */
export function healthReport(snapshot: AutomationsSnapshot): HealthReport {
  const { now, timeZone } = snapshot;
  const at = (value: number) => formatInstant(value, timeZone, now);
  const week = snapshot.runs.filter((run) => (run.endedAt ?? run.dueAt) >= now - WEEK);
  const lines = [
    `${count(snapshot.automations.filter((entry) => entry.enabled).length, "automation")} on, ${(() => { const paused = snapshot.automations.filter((entry) => !entry.enabled).length; return paused ? `${paused} paused` : "none paused"; })()}.`,
    `This week: ${count(week.filter((run) => run.status === "done").length, "run")} done, ${count(week.filter((run) => run.status === "failed" || run.status === "limit").length, "run")} failed or stopped at a limit, ${count(week.filter((run) => run.status === "missed").length, "missed time")}, ${count(week.filter((run) => run.status === "skipped").length, "skipped run")}.`,
    snapshot.webhookProblem ? `Webhooks cannot receive: ${snapshot.webhookProblem}` : snapshot.webhookBase ? `Webhooks listen on ${snapshot.webhookBase} (this computer only).` : "The webhook listener is not running.",
    snapshot.settings.keepAwake ? "The computer stays awake while automations are due." : "The computer may sleep; runs it sleeps through are caught up late, within 12 hours.",
    `${count(snapshot.waits.length, "open wait")}, ${count(snapshot.goals.filter((goal) => goal.status === "working").length, "goal")} working.`,
  ];
  if (snapshot.problem) lines.unshift(snapshot.problem);
  const automations = snapshot.automations.map((entry): AutomationHealth => {
    const runs = week.filter((run) => run.automationId === entry.id);
    const failed = runs.filter((run) => run.status === "failed" || run.status === "limit");
    const notes: string[] = [];
    let level: AutomationHealth["level"] = "ok";
    if (entry.needs) { level = "problem"; notes.push(`Needs you: ${entry.needs.detail}`); }
    // A-1124: runs the app kept from starting (a paused bot, a usage cap), counted since the last real run.
    const held = heldSummary(snapshot.runs.filter((run) => run.automationId === entry.id), entry.timeZone, now);
    if (held) { if (level === "ok") level = "warning"; notes.push(held); }
    if (entry.retryAt) { level = level === "problem" ? level : "warning"; notes.push(`Retrying at ${at(entry.retryAt)} after ${count(entry.failures, "failure")}.`); }
    if (failed.length) { if (level === "ok") level = "warning"; notes.push(`${count(failed.length, "run")} of ${runs.length} failed this week; last: ${failed.at(-1)!.detail ?? failed.at(-1)!.status}.`); }
    const missed = runs.filter((run) => run.status === "missed").length;
    if (missed) { if (level === "ok") level = "warning"; notes.push(`${count(missed, "time")} missed while the app was closed or asleep.`); }
    if (entry.enabled && entry.kind === "schedule" && entry.nextAt === null) notes.push("No more runs are scheduled.");
    if (entry.kind === "webhook" && entry.webhook?.lastReceivedAt) notes.push(`Last call accepted ${at(entry.webhook.lastReceivedAt)}.`);
    if (entry.kind === "app" && entry.app?.lastPolledAt) notes.push(`Last checked ${at(entry.app.lastPolledAt)}.`);
    if (!notes.length) notes.push(runs.length ? `${count(runs.length, "run")} this week, all fine.` : entry.enabled ? "No runs this week yet." : "Paused.");
    return { id: entry.id, name: entry.name, level, lines: notes };
  }).sort((a, b) => ["problem", "warning", "ok"].indexOf(a.level) - ["problem", "warning", "ok"].indexOf(b.level));
  return { at: now, lines, automations };
}
