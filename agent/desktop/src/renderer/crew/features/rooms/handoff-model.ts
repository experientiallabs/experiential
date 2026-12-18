import type { RunEvent } from "../../../../shared.js";
import type { Delegation } from "../../crew-events.js";
import { t } from "../../locales/use-locale.js";

/** `waiting`: the lead's call waits for your approval. `asking` / `answer`: the teammate asked a question (the lead decides, or it waits for your answer). */
export type HandoffState = "queued" | "working" | "waiting" | "asking" | "answer" | "done" | "failed" | "stopped";
/** A recorded hand-off's state (the assignments feature's record), when there is one. */
export function recordState(status: "queued" | "working" | "needs_input" | "waiting" | "done" | "failed" | "cancelled", approvalPending: boolean): HandoffState {
  switch (status) {
    case "queued": return "queued";
    case "working": return approvalPending ? "waiting" : "working";
    case "needs_input": return "asking";
    case "waiting": return "answer";
    case "done": return "done";
    case "failed": return "failed";
    case "cancelled": return "stopped";
  }
}
/** A hand-off's chip: what the teammate is doing, as the lead's run stands. */
export function handoffState(item: Delegation, running: boolean, approvalPending: boolean): HandoffState {
  if (item.status === "done") return "done";
  if (item.status === "failed") return "failed";
  if (!running) return "stopped";
  return approvalPending ? "waiting" : "working";
}
export function chipText(state: HandoffState, problem?: string): string {
  switch (state) {
    case "queued": return t("teams.handoff.queued");
    case "working": return t("crew.thread.working");
    case "waiting": return t("teams.handoff.waiting");
    case "asking": return t("teams.handoff.asking");
    case "answer": return t("teams.handoff.answer");
    case "done": return t("crew.thread.done");
    case "failed": return problem ? t("teams.handoff.failed", { problem: problem.replace(/^\d{3} \([^)]*\):\s*/, "") }) : t("crew.thread.couldNotFinish");
    case "stopped": return t("crew.thread.stopped");
  }
}

/** The "Done when:" line of a task, if it has one. */
export function doneWhen(task: string): string | undefined {
  return /^\s*done when:\s*(.+)$/im.exec(task)?.[1]?.trim();
}
/** File paths an answer names, such as `notes/plan.md`. */
export function filesIn(answer: string): string[] {
  const found = answer.match(/(?:^|[\s(`'"])((?:[\w.-]+\/)*[\w-][\w.-]*\.(?:md|txt|csv|json|ts|tsx|js|py|html|css|pdf|png|jpg|yaml|yml|docx|xlsx))(?=[\s)`'".,:;]|$)/gm) ?? [];
  return [...new Set(found.map((match) => match.replace(/^[\s(`'"]/, "")))].slice(0, 8);
}

/** How long a subagent call took, from its start to its end, in the run's events. */
export function callDuration(events: readonly RunEvent[], callId: string): number | undefined {
  const start = events.find((event) => event.type === "tool_start" && event.id === callId);
  const end = events.find((event) => event.type === "tool_end" && event.id === callId);
  return start && end ? end.ts - start.ts : undefined;
}
export function durationLabel(ms: number): string {
  const seconds = Math.max(1, Math.round(ms / 1000));
  return seconds < 60 ? t("teams.handoff.seconds", { seconds }) : t("teams.handoff.minutes", { minutes: Math.floor(seconds / 60), seconds: seconds % 60 });
}

/** The live line above the message box while a teammate works on a hand-off. */
export function exchangeLine(lead: string, teammate: string, item: Delegation, events: readonly RunEvent[]): string {
  if (item.status === "done") { const ms = callDuration(events, item.callId); return ms !== undefined ? t("teams.handoff.answeredIn", { name: teammate, duration: durationLabel(ms) }) : t("teams.handoff.answered", { name: teammate }); }
  if (item.status === "failed") return /time/i.test(item.problem ?? "") ? t("teams.handoff.outOfTime", { name: teammate }) : t("teams.handoff.couldNotFinish", { name: teammate });
  return item.answer ? t("teams.handoff.workingOn", { name: teammate }) : t("teams.handoff.asking2", { lead, name: teammate });
}
