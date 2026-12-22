import type { RunEvent, Turn } from "../../../../shared.js";
import { narration } from "../activity/steps.js";
import { t } from "../../locales/use-locale.js";

/**
 * How a bot's turn ended, as one calm row: what happened in plain words, the raw message behind a
 * "Details" disclosure, and the one fix that helps. Built from the run's `run_end` status, its
 * error events (with the runner's codes, agent/src/runner/errors.ts) and the model's stop reason.
 */
export type EndingKind =
  | "none" | "stopped" | "failed" | "partly_done" | "out_of_credits" | "spend_limit" | "model_unavailable"
  | "rate_limited" | "stream_dropped" | "too_large" | "max_length" | "run_limit" | "restart_limit"
  | "interrupted" | "stalled" | "refused" | "form_declined" | "notice";

/** The control under the row: none, the model picker, the Credits page or a scheduled retry. */
export type EndingFix = "switch_model" | "credits" | "retry_at";

export interface EndingInfo {
  kind: EndingKind;
  /** Red only for real failures; a stop or a limit is quiet. */
  tone: "quiet" | "danger";
  /** The short headline (t("chatui.plan.stopped"), t("chatui.end.failed"), t("chatui.end.partlyDone")). */
  title: string;
  /** One or two plain sentences. `{name}` is replaced with the bot's name. */
  cause: string;
  /** The raw message(s), behind "Details". */
  details: string | null;
  /** Whether Retry makes sense for this ending (shown only on the latest turn). */
  retryable: boolean;
  fix: EndingFix | null;
  /** For a rate limit: when the gateway allows the next try (epoch ms). */
  retryAt: number | null;
}

type ErrorEvent = Extract<RunEvent, { type: "error" }>;

function info(kind: EndingKind, title: string, cause: string, rest: Partial<EndingInfo> = {}): EndingInfo {
  return { kind, tone: "danger", title, cause, details: null, retryable: true, fix: null, retryAt: null, ...rest };
}

const NONE: EndingInfo = info("none", "", "", { tone: "quiet", retryable: false });

/** When a rate-limited call may be tried again, from the runner's "(until 14:05)" or "wait 3 minutes". */
export function retryTime(message: string, now: number): number | null {
  const until = /until (\d{1,2}):(\d{2})\s*([AaPp][Mm])?/.exec(message);
  if (until) {
    let hours = Number(until[1]) % 24;
    const minutes = Number(until[2]);
    const half = until[3]?.toLowerCase();
    if (half === "pm" && hours < 12) hours += 12;
    if (half === "am" && hours === 12) hours = 0;
    const at = new Date(now);
    at.setHours(hours, minutes, 0, 0);
    if (at.getTime() <= now - 60_000) at.setDate(at.getDate() + 1);
    return at.getTime();
  }
  const wait = /wait (\d+) (second|minute|hour)s?(?: (\d+) minutes?)?/.exec(message);
  if (wait) {
    const unit = wait[2] === "second" ? 1000 : wait[2] === "minute" ? 60_000 : 3_600_000;
    return now + Number(wait[1]) * unit + Number(wait[3] ?? 0) * 60_000;
  }
  return null;
}

/** The HTTP status a model error starts with ("500 Internal ..."), if any. */
function httpStatus(message: string): number | null {
  const match = /^(?:Error: )?(\d{3})\b/.exec(message.trim());
  return match ? Number(match[1]) : null;
}

function classifyError(error: ErrorEvent, all: string, now: number): EndingInfo {
  const message = error.message;
  const details = all;
  const status = httpStatus(message);
  switch (error.code) {
    case "model_unavailable": return info("model_unavailable", t("chatui.end.failed"), t("chatui.end.modelUnavailable"), { details, fix: "switch_model", retryable: false });
    case "insufficient_credits":
      return /spend limit|budget|limit for this key/i.test(message)
        ? info("spend_limit", t("chatui.end.spendLimit"), t("chatui.end.spendLimitCause"), { details, fix: "credits", retryable: false })
        : info("out_of_credits", t("chatui.end.outOfCredits"), t("chatui.end.outOfCreditsCause"), { details, fix: "credits", retryable: false });
    case "rate_limited": break;
    case "run_limit": return info("run_limit", t("chatui.end.limit"), t("chatui.end.stepLimitCause"), { tone: "quiet", retryable: false });
    case "restart_limit": return info("restart_limit", t("chatui.end.failed"), t("chatui.end.restartLimitCause"), { details });
    case "interrupted": return info("stream_dropped", t("chatui.end.dropped"), t("chatui.end.droppedRepeat"), { details });
    default: break;
  }
  if (/asked you to fill in|elicitation/i.test(message)) {
    return info("form_declined", t("chatui.end.formDeclined"), message, { tone: "quiet", retryable: false });
  }
  if (error.code === "rate_limited" || status === 429 || /rate.?limit|asked to wait/i.test(message)) {
    const at = retryTime(message, now);
    return info("rate_limited", t("chatui.end.rateLimited"), at ? t("chatui.end.busy") : t("chatui.end.busyWait"),
      { details, fix: at ? "retry_at" : null, retryAt: at });
  }
  if (status === 402 || /insufficient|out of credits/i.test(message)) {
    return info("out_of_credits", t("chatui.end.outOfCredits"), t("chatui.end.outOfCreditsCause"), { details, fix: "credits", retryable: false });
  }
  if (/context.?length|too large|maximum context|too many tokens|prompt is too long/i.test(message) || status === 413) {
    return info("too_large", t("chatui.end.tooLarge"), t("chatui.end.tooLargeCause"), { details, fix: "switch_model", retryable: false });
  }
  if (/content.?filter|safety|refus|content policy|flagged/i.test(message)) {
    return info("refused", t("chatui.end.refused"), t("chatui.end.refusedCause"), { details, fix: "switch_model" });
  }
  if (/interrupted after it started|\bstream (?:ended|closed|dropped|interrupted|error)|ECONNRESET|socket hang up|terminated|network|fetch failed/i.test(message)) {
    return info("stream_dropped", t("chatui.end.dropped"), t("chatui.end.droppedCause"), { details });
  }
  if ((status === 403 || status === 404) && /model/i.test(message)) {
    return info("model_unavailable", t("chatui.end.failed"), t("chatui.end.modelUnavailable"), { details, fix: "switch_model", retryable: false });
  }
  if (status !== null && status >= 500) return info("failed", t("chatui.end.failed"), t("chatui.end.serviceError", { status: String(status) }), { details });
  if (status === 401) return info("failed", t("chatui.end.failed"), t("chatui.end.signIn"), { details });
  return info("failed", t("chatui.end.failed"), t("chatui.end.couldNotFinish"), { details });
}

/** A raw model or gateway error ("402 (invalid_request_error): ...") as the plain headline and sentence a person reads. */
export function plainError(message: string, now = Date.now(), code?: string): { title: string; cause: string } {
  const ending = classifyError({ type: "error", message, ...(code ? { code } : {}) } as ErrorEvent, message, now);
  return { title: ending.title, cause: ending.cause };
}

/** Whether text is a wire error (an HTTP status, an error class or type) rather than words written for a person. */
export function looksLikeWireError(text: string): boolean {
  return /^(?:Error: )?\d{3}\b|^\w*Error:|\(\w+_error\)|\b\w+_error\b/.test(text.trim());
}

/** The model's stop reason on its last call ("stop", "length", "toolUse", "error", ...). */
function lastStopReason(events: readonly RunEvent[]): string | undefined {
  const turn = events.findLast((event) => event.type === "turn");
  return turn?.type === "turn" ? turn.stopReason : undefined;
}

/** Classify how a turn ended. "none" while it has not ended or ended cleanly. */
export function turnEnding(turn: Pick<Turn, "events">, now = Date.now()): EndingInfo {
  const events = turn.events;
  const end = events.findLast((event) => event.type === "run_end");
  if (!end || end.type !== "run_end") return NONE;
  const errors = events.filter((event): event is RunEvent & ErrorEvent => event.type === "error");
  const raw = errors.map((error) => error.message).join("\n\n") || null;
  const stopReason = lastStopReason(events);
  switch (end.status) {
    case "aborted": {
      // Stopped by the app for making no progress, not by the person.
      const stalled = errors.find((error) => error.code === "stalled");
      const minutes = stalled ? /(\d+) minutes/.exec(stalled.message)?.[1] : undefined;
      if (stalled) return info("stalled", t("chatActions.stalledTitle"), t("chatActions.stalledCause", { minutes: minutes ?? "?" }), { tone: "quiet" });
      return info("stopped", t("chatui.plan.stopped"), t("chatui.end.youStopped"), { tone: "quiet" });
    }
    case "interrupted":
      // The bot's process died on its own: a crash the person can retry, not an app restart.
      if (errors.some((error) => error.code === "runner_exited")) return info("interrupted", t("shell2.runner.title"), t("shell2.runner.cause"), { details: raw });
      return info("interrupted", t("run.interrupted"), t("chatui.end.interruptedCause"), { tone: "quiet", details: raw });
    case "limit": {
      const ran = errors.find((error) => error.code === "run_limit" || error.code === "tool_call_limit");
      // The runner's own words name the limit it hit (steps, or a bot's tool-call limit); fall back to the step limit.
      return ran || !raw ? info("run_limit", t("chatui.end.limit"), ran?.message.trim() || t("chatui.end.stepLimitCause"), { tone: "quiet", retryable: false })
        : info("run_limit", t("chatui.end.limit"), t("chatui.end.outOfTime"), { tone: "quiet", retryable: false, details: raw });
    }
    case "error": {
      const primary = errors.findLast((error) => error.code !== undefined) ?? errors.at(-1);
      if (!primary) return info("failed", t("chatui.end.failed"), t("chatui.end.couldNotFinish"));
      return classifyError(primary, raw ?? primary.message, now);
    }
    // A turn that completed is not run again (the host's Retry takes only a turn that did not finish).
    case "complete": {
      if (stopReason === "length") return info("max_length", t("chatui.end.cutShort"), t("chatui.end.maxLengthCause"), { tone: "quiet", retryable: false });
      if (stopReason === "content_filter" || stopReason === "refusal" || stopReason === "sensitive") {
        return info("refused", t("chatui.end.refused"), t("chatui.end.refusedCause"), { tone: "quiet", retryable: false, details: raw });
      }
      const failedTools = failedToolNames(events);
      const replied = events.some((event) => event.type === "text" && event.delta.trim() !== "");
      if (replied && failedTools.length > 0) {
        return info("partly_done", t("chatui.end.partlyDone"), t("chatui.end.partlyDoneCause"), { tone: "quiet", retryable: false, details: failedTools.join("\n") });
      }
      const elicitation = errors.find((error) => /asked you to fill in|elicitation/i.test(error.message));
      if (elicitation) return info("form_declined", t("chatui.end.formDeclined"), elicitation.message, { tone: "quiet", retryable: false });
      if (raw) return info("notice", t("chatui.end.note"), raw, { tone: "quiet", retryable: false });
      return NONE;
    }
  }
}

/**
 * Tools that ask the person for something (a key, a sign-in, taking over the screen, an app). Their
 * "failure" is the person's answer (declined, skipped, not now), a choice its own card shows, never a
 * step that did not work.
 */
const ASKS_THE_PERSON = new Set(["ask_user", "request_credential", "request_secret", "request_hand_off", "request_connector", "suggest_connector",
  "request_sign_in", "request_login", "browser_request_sign_in", "request_computer"]);
const PERSON_SAID_NO = /declined|skipped|did not answer|not saved|cancel(?:l?ed)?\b|not now/i;

/** One line per failed tool step: the tool, its target and the first line of its output. */
function failedToolNames(events: readonly RunEvent[]): string[] {
  const starts = new Map<string, { name: string; args: Record<string, unknown> }>();
  const failed: string[] = [];
  for (const event of events) {
    if (event.type === "tool_start") starts.set(event.id, { name: event.name, args: event.args });
    if (event.type === "tool_end" && event.isError) {
      const start = starts.get(event.id);
      if ((start && ASKS_THE_PERSON.has(start.name)) || PERSON_SAID_NO.test(event.output)) continue;
      const target = start && ["path", "file_path", "command", "url", "query"].map((key) => start.args[key]).find((value) => typeof value === "string");
      const first = event.output.trim().split("\n")[0] ?? "";
      failed.push(`${event.name}${target ? ` ${String(target)}` : ""}: ${first}`.trim());
    }
  }
  return failed;
}

/** For screen readers, when a turn finishes. Approval prompts are announced by the message row. */
export function announcement(turn: Pick<Turn, "events">, speakerName: string): string | null {
  const ending = turnEnding(turn);
  if (!turn.events.some((event) => event.type === "run_end")) return null;
  switch (ending.kind) {
    case "stopped": return t("chatui.announce.stopped", { name: speakerName });
    case "partly_done": return t("chatui.announce.partlyDone", { name: speakerName });
    case "none": case "notice": case "max_length": case "run_limit": case "form_declined": {
      const segments = narration(turn.events).reply.replace(/\s+/g, " ").trim();
      if (!segments) return t("chatui.announce.finished", { name: speakerName });
      const clipped = segments.length > 140 ? `${segments.slice(0, 140)}…` : segments;
      return t("chatui.announce.replied", { name: speakerName, reply: clipped });
    }
    default: return t("chatui.announce.failed", { name: speakerName });
  }
}
