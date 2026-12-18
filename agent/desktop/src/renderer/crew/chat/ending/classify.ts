import type { RunEvent, Turn } from "../../../../shared.js";
import { narration } from "../activity/steps.js";

/**
 * How a bot's turn ended, as one calm row: what happened in plain words, the raw message behind a
 * "Details" disclosure, and the one fix that helps. Built from the run's `run_end` status, its
 * error events (with the runner's codes, agent/src/runner/errors.ts) and the model's stop reason.
 */
export type EndingKind =
  | "none" | "stopped" | "failed" | "partly_done" | "out_of_credits" | "spend_limit" | "model_unavailable"
  | "rate_limited" | "stream_dropped" | "too_large" | "max_length" | "run_limit" | "restart_limit"
  | "interrupted" | "refused" | "form_declined" | "notice";

/** The control under the row: none, the model picker, the Credits page or a scheduled retry. */
export type EndingFix = "switch_model" | "credits" | "retry_at";

export interface EndingInfo {
  kind: EndingKind;
  /** Red only for real failures; a stop or a limit is quiet. */
  tone: "quiet" | "danger";
  /** The short headline ("Stopped", "Failed", "Partly done"). */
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
    case "model_unavailable": return info("model_unavailable", "Failed", "This model is not available to your account. Pick another model and try again.", { details, fix: "switch_model", retryable: false });
    case "insufficient_credits":
      return /spend limit|budget|limit for this key/i.test(message)
        ? info("spend_limit", "Spend limit reached", "This key reached its spend limit. Ask the owner to raise it, or add credits.", { details, fix: "credits", retryable: false })
        : info("out_of_credits", "Out of credits", "You're out of credits. Add credits, then try again.", { details, fix: "credits", retryable: false });
    case "rate_limited": break;
    case "run_limit": return info("run_limit", "Reached its limit", "{name} reached its step limit for one message. Send a message to continue.", { tone: "quiet", retryable: false });
    case "restart_limit": return info("restart_limit", "Failed", "{name} stopped after restarting too many times.", { details });
    case "interrupted": return info("stream_dropped", "Connection dropped", "The connection to the model kept dropping. Check what already ran, then send a follow-up to continue.", { details });
    default: break;
  }
  if (/asked you to fill in|elicitation/i.test(message)) {
    return info("form_declined", "Form declined", message, { tone: "quiet", retryable: false });
  }
  if (error.code === "rate_limited" || status === 429 || /rate.?limit|asked to wait/i.test(message)) {
    const at = retryTime(message, now);
    return info("rate_limited", "Rate limited", at ? "The model is busy for your account right now." : "The model is busy for your account right now. Wait a moment, then try again.",
      { details, fix: at ? "retry_at" : null, retryAt: at });
  }
  if (status === 402 || /insufficient|out of credits/i.test(message)) {
    return info("out_of_credits", "Out of credits", "You're out of credits. Add credits, then try again.", { details, fix: "credits", retryable: false });
  }
  if (/context.?length|too large|maximum context|too many tokens|prompt is too long/i.test(message) || status === 413) {
    return info("too_large", "Too large", "This message is too large for {model}. Start a new chat or pick a model that accepts more.", { details, fix: "switch_model", retryable: false });
  }
  if (/content.?filter|safety|refus|content policy|flagged/i.test(message)) {
    return info("refused", "Stopped by a safety check", "The provider's safety check stopped this reply. Rephrase the request or pick another model.", { details, fix: "switch_model" });
  }
  if (/interrupted after it started|\bstream (?:ended|closed|dropped|interrupted|error)|ECONNRESET|socket hang up|terminated|network|fetch failed/i.test(message)) {
    return info("stream_dropped", "Connection dropped", "The reply was cut off partway. Check what already ran, then send a follow-up to continue.", { details });
  }
  if ((status === 403 || status === 404) && /model/i.test(message)) {
    return info("model_unavailable", "Failed", "This model is not available to your account. Pick another model and try again.", { details, fix: "switch_model", retryable: false });
  }
  if (status !== null && status >= 500) return info("failed", "Failed", `The model service had a problem and did not answer (error ${status}).`, { details });
  if (status === 401) return info("failed", "Failed", "The gateway did not accept your sign in. Sign in again, then try again.", { details });
  return info("failed", "Failed", "{name} could not finish this.", { details });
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
    case "aborted": return info("stopped", "Stopped", "You stopped this.", { tone: "quiet" });
    case "interrupted":
      return info("interrupted", "Interrupted", "This turn was interrupted when the app restarted. Review its work before continuing.", { tone: "quiet", details: raw });
    case "limit": {
      const ran = errors.find((error) => error.code === "run_limit" || error.code === "tool_call_limit");
      // The runner's own words name the limit it hit (steps, or a bot's tool-call limit); fall back to the step limit.
      return ran || !raw ? info("run_limit", "Reached its limit", ran?.message.trim() || "{name} reached its step limit for one message. Send a message to continue.", { tone: "quiet", retryable: false })
        : info("run_limit", "Reached its limit", "{name} ran out of time for this message. Send a message to continue.", { tone: "quiet", retryable: false, details: raw });
    }
    case "error": {
      const primary = errors.findLast((error) => error.code !== undefined) ?? errors.at(-1);
      if (!primary) return info("failed", "Failed", "{name} could not finish this.");
      return classifyError(primary, raw ?? primary.message, now);
    }
    case "complete": {
      if (stopReason === "length") return info("max_length", "Cut short", "{name} reached its maximum length for one reply. Ask it to continue.", { tone: "quiet", retryable: false });
      if (stopReason === "content_filter" || stopReason === "refusal" || stopReason === "sensitive") {
        return info("refused", "Stopped by a safety check", "The provider's safety check stopped this reply. Rephrase the request or pick another model.", { fix: "switch_model", details: raw });
      }
      const failedTools = failedToolNames(events);
      const replied = events.some((event) => event.type === "text" && event.delta.trim() !== "");
      if (replied && failedTools.length > 0) {
        return info("partly_done", "Partly done", "The reply came back, but a step didn't work.", { tone: "quiet", details: failedTools.join("\n") });
      }
      const elicitation = errors.find((error) => /asked you to fill in|elicitation/i.test(error.message));
      if (elicitation) return info("form_declined", "Form declined", elicitation.message, { tone: "quiet", retryable: false });
      if (raw) return info("notice", "Note", raw, { tone: "quiet", retryable: false });
      return NONE;
    }
  }
}

/** One line per failed tool step: the tool, its target and the first line of its output. */
function failedToolNames(events: readonly RunEvent[]): string[] {
  const starts = new Map<string, { name: string; args: Record<string, unknown> }>();
  const failed: string[] = [];
  for (const event of events) {
    if (event.type === "tool_start") starts.set(event.id, { name: event.name, args: event.args });
    if (event.type === "tool_end" && event.isError) {
      const start = starts.get(event.id);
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
    case "stopped": return `${speakerName} stopped`;
    case "partly_done": return `${speakerName} partly done`;
    case "none": case "notice": case "max_length": case "run_limit": case "form_declined": {
      const segments = narration(turn.events).reply.replace(/\s+/g, " ").trim();
      if (!segments) return `${speakerName} finished`;
      const clipped = segments.length > 140 ? `${segments.slice(0, 140)}…` : segments;
      return `${speakerName} replied: ${clipped}`;
    }
    default: return `${speakerName} failed`;
  }
}
