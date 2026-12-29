/** Cloud sessions' pure parts: an agent's state word, a refusal's one line, schedules to and from the form, turns for the transcript. */
import type { CloudAgent, CloudFailure, CloudLastRun, CloudSchedule, CloudScheduleBody, CloudTurn } from "../../../cloud-types.js";
import type { RunEvent, Turn } from "../../../shared.js";
import type { Repeat, ScheduleForm } from "../automations/schedule-form.js";
import { t } from "../locales/use-locale.js";

/** What the sidebar and the chat say about an agent's machine. */
export type CloudState = "sleeping" | "waking" | "running" | "keptOn" | "working" | "off" | "noCredits";

/**
 * The platform's state precedence, row by row: out of credits; turned off (desired stopped); waking
 * (container starting); kept on, working (process busy) or running while the container runs; else
 * sleeping (container stopped, stopping or not reported while the agent is on).
 */
/** Agents Keep on was just turned on for here, and when: the machine's report of it lags up to a minute. */
const keptOnAt = new Map<string, number>();
/** How long Keep on shows before the machine reports it (the host's list is read every few seconds meanwhile). */
export const KEEP_ON_SETTLE_MS = 90_000;
/** Keep on answered for this agent: show it at once instead of the stale report. */
export function noteKeptOn(agentId: string, at = Date.now()): void { keptOnAt.set(agentId, at); }

export function cloudState(agent: CloudAgent, now = Date.now()): CloudState {
  if (agent.outOfCredits || agent.stoppedForCredits) return "noCredits";
  if (agent.desired === "stopped") return "off";
  if (agent.container === "starting") return "waking";
  if (agent.container === "running") {
    if (agent.keepOn) return "keptOn";
    if (agent.process === "busy") return "working";
    return "running";
  }
  // Keep on was just turned on here: the answer said so, and the machine's own report follows.
  if (agent.keepOn && now - (keptOnAt.get(agent.agentId) ?? -Infinity) < KEEP_ON_SETTLE_MS) return "keptOn";
  return "sleeping";
}
export const cloudStateWord = (state: CloudState): string => t(`cloud.state.${state}`);

/** What the person can do about a refusal, drawn as the line's one button. */
export type CloudFix = "buyCredits" | "signIn" | "retry" | "turnOn" | "pickModel" | "verify" | null;
export interface CloudProblem { text: string; fix: CloudFix }

const CREDIT_CODES = new Set(["no_credits", "insufficient_credits", "payment_required", "out_of_credits", "credits_exhausted", "skipped_no_credits"]);

/** A refusal in one line with its fix. Codes the contract names get their own words; anything else keeps the server's sentence. */
export function cloudProblem(failure: CloudFailure): CloudProblem {
  if (failure.code !== "verification_required" && (failure.status === 402 || CREDIT_CODES.has(failure.code))) return { text: t("cloud.problem.credits"), fix: "buyCredits" };
  switch (failure.code) {
    case "key_has_no_owner": return { text: t("cloud.problem.noOwner"), fix: "signIn" };
    case "key_required": case "not_signed_in": return { text: t("cloud.problem.signIn"), fix: "signIn" };
    case "customer_plan_key_scope": return { text: t("cloud.problem.planKey"), fix: "signIn" };
    case "model_api_only_key": return { text: t("cloud.problem.agentKey"), fix: "signIn" };
    case "offline": case "timeout": return { text: t("cloud.problem.offline"), fix: "retry" };
    case "no_host_capacity": return { text: t("cloud.problem.capacity"), fix: "retry" };
    case "run_active": return { text: t("cloud.problem.runActive"), fix: null };
    case "agent_stopped": return { text: t("cloud.problem.stopped"), fix: "turnOn" };
    case "run_ended": return { text: t("cloud.problem.runEnded"), fix: null };
    case "agent_model_restricted": case "invalid_model": return { text: t("cloud.problem.model"), fix: "pickModel" };
    case "agent_not_found": case "unavailable": return { text: t("cloud.problem.gone"), fix: null };
    case "stream_closed": return { text: t("cloud.problem.stream"), fix: "retry" };
    case "host_offline": return { text: t("cloud.problem.hostOffline"), fix: "retry" };
    case "invalid_path": case "outside_workspace": return { text: t("cloud.problem.outsideWorkspace"), fix: null };
    case "not_a_file": return { text: t("cloud.problem.notAFile"), fix: null };
    case "not_a_directory": return { text: t("cloud.problem.notAFolder"), fix: null };
    case "not_found": case "file_not_found": return { text: t("cloud.problem.fileNotFound"), fix: "retry" };
    case "too_large": return { text: t("cloud.problem.tooLarge"), fix: null };
    case "file_requests_busy": return { text: t("cloud.problem.busy"), fix: "retry" };
    case "host_refused": return { text: t("cloud.problem.hostRefused"), fix: "retry" };
    case "host_timeout": return { text: t("cloud.problem.hostTimeout"), fix: "retry" };
    case "checksum_mismatch": case "link_expired": return { text: t("cloud.problem.download"), fix: "retry" };
    case "verification_required": return { text: t("cloud.verify.title"), fix: "verify" };
    default: return { text: failure.message || t("cloud.problem.generic"), fix: failure.status >= 500 || failure.status === 0 ? "retry" : null };
  }
}

/** The Repeat choices the cloud scheduler takes (it runs intervals and five-field cron in a time zone). */
export const CLOUD_REPEATS: readonly Repeat[] = ["interval", "daily", "weekdays", "weekly", "cron"];

/** The API schedule a form describes. Throws a readable message for an interval out of range. */
export function scheduleBody(form: ScheduleForm, timeZone: string, prompt: string, enabled: boolean, limits?: { min: number; max: number }): CloudScheduleBody {
  const [hour, minute] = form.time.split(":").map((part) => Number(part));
  const at = `${minute ?? 0} ${hour ?? 0}`;
  switch (form.repeat) {
    case "interval": {
      const seconds = Math.round(form.everyMinutes * 60);
      const min = limits?.min ?? 60;
      const max = limits?.max ?? 604_800;
      if (!Number.isFinite(seconds) || seconds < min || seconds > max) throw new Error(t("cloud.schedule.intervalRange", { min: Math.ceil(min / 60), max: Math.floor(max / 60) }));
      return { intervalSeconds: seconds, prompt, enabled };
    }
    case "daily": return { cron: `${at} * * *`, timezone: timeZone, prompt, enabled };
    case "weekdays": return { cron: `${at} * * 1-5`, timezone: timeZone, prompt, enabled };
    case "weekly": {
      if (!form.days.length) throw new Error(t("cloud.schedule.chooseDay"));
      return { cron: `${at} * * ${[...form.days].sort((a, b) => a - b).join(",")}`, timezone: timeZone, prompt, enabled };
    }
    case "cron": {
      if (form.cron.trim().split(/\s+/).length !== 5) throw new Error(t("cloud.schedule.cronFields"));
      return { cron: form.cron.trim().replace(/\s+/g, " "), timezone: timeZone, prompt, enabled };
    }
    default: throw new Error(t("cloud.schedule.unsupported"));
  }
}

const pad = (value: number) => String(value).padStart(2, "0");
/** The form for a saved schedule: a simple cron reads as daily, weekdays or weekly; anything else stays cron. */
export function formOfSchedule(schedule: CloudSchedule, base: ScheduleForm): { form: ScheduleForm; timeZone: string | null } {
  if (schedule.kind === "interval") return { form: { ...base, repeat: "interval", everyMinutes: Math.max(1, Math.round(schedule.intervalSeconds / 60)) }, timeZone: null };
  const match = /^(\d{1,2}) (\d{1,2}) \* \* (\*|1-5|[0-7](?:,[0-7])*)$/.exec(schedule.cron.trim());
  if (match) {
    const time = `${pad(Number(match[2]))}:${pad(Number(match[1]))}`;
    const days = match[3]!;
    if (days === "*") return { form: { ...base, repeat: "daily", time }, timeZone: schedule.timezone };
    if (days === "1-5") return { form: { ...base, repeat: "weekdays", time }, timeZone: schedule.timezone };
    return { form: { ...base, repeat: "weekly", time, days: [...new Set(days.split(",").map((day) => Number(day) % 7))] }, timeZone: schedule.timezone };
  }
  return { form: { ...base, repeat: "cron", cron: schedule.cron }, timeZone: schedule.timezone };
}

/** "Every 2 hours", "Weekdays at 08:00 (Europe/Amsterdam)", or the cron line. */
export function scheduleSummary(schedule: CloudSchedule): string {
  if (schedule.kind === "interval") {
    const minutes = Math.round(schedule.intervalSeconds / 60);
    // "Every minute" and "Every hour" are their own words: a plural `.one` form also serves 21, 31... in some languages.
    if (minutes === 1) return t("cloud.schedule.everyMinute");
    if (minutes === 60) return t("cloud.schedule.everyHour");
    return minutes % 60 === 0 ? t("cloud.schedule.everyHours", { count: minutes / 60 }) : t("cloud.schedule.everyMinutes", { count: minutes });
  }
  const match = /^(\d{1,2}) (\d{1,2}) \* \* (\*|1-5)$/.exec(schedule.cron.trim());
  if (match) return t(match[3] === "*" ? "cloud.schedule.dailyAt" : "cloud.schedule.weekdaysAt", { time: `${pad(Number(match[2]))}:${pad(Number(match[1]))}`, zone: schedule.timezone });
  return t("cloud.schedule.cronIn", { cron: schedule.cron, zone: schedule.timezone });
}

const OUTCOMES = new Set(["started", "skipped_busy", "skipped_offline", "skipped_stopped", "skipped_no_credits", "skipped_invalid"]);
/** The last due slot in plain words, with the time it came due. */
export function lastRunLine(last: CloudLastRun, when: string): string {
  if (last.outcome === "started") {
    const status = last.runStatus;
    if (status === "complete") return t("cloud.lastRun.complete", { when });
    if (status === "error" || status === "interrupted" || status === "limit") return t("cloud.lastRun.failed", { when });
    if (status === "aborted") return t("cloud.lastRun.stopped", { when });
    return t("cloud.lastRun.started", { when });
  }
  return OUTCOMES.has(last.outcome) ? t(`cloud.lastRun.${last.outcome}`, { when }) : t("cloud.lastRun.other", { when, outcome: last.outcome });
}

/** A cloud turn as the shared transcript draws it; unknown kinds are counted for a quiet row instead. */
export function turnOf(turn: CloudTurn, index: number): { turn: Turn; unsupported: number } {
  const events = turn.events.filter((event): event is RunEvent => event.type !== "unsupported");
  const unsupported = turn.events.length - events.length;
  // A turn just sent shows its message before the first event arrives.
  if (!events.some((event) => event.type === "run_start")) {
    events.unshift({ seq: 0, ts: Date.parse(turn.run.startedAt) || 0, type: "run_start", runId: turn.run.runId, model: turn.run.model, prompt: turn.run.prompt, attachments: [], restored: false });
  }
  return { turn: { id: turn.run.runId, index, events }, unsupported };
}

/** Whether a turn's events show this message arriving mid-turn (a delivered steer). */
export function steerDelivered(turns: readonly CloudTurn[], runId: string, text: string): boolean {
  const turn = turns.find((entry) => entry.run.runId === runId);
  return !!turn?.events.some((event) => event.type === "user_message" && event.text.trim() === text.trim());
}

/**
 * A tool's path as the Files routes take it (relative to the workspace), or null for one they cannot
 * open: tool events name files by absolute path under the agent's `workspaceRoot`, which is stripped;
 * an absolute path outside it (or any absolute path when the root is unknown) is not the workspace's.
 */
export function workspacePath(path: string, root: string | null): string | null {
  let value = path.trim().replace(/\\/g, "/");
  if (value.startsWith("/")) {
    if (!root || !value.startsWith(`${root}/`)) return null;
    value = value.slice(root.length + 1);
  }
  value = value.replace(/^(\.\/)+/, "");
  if (!value || value.split("/").includes("..")) return null;
  return value;
}
