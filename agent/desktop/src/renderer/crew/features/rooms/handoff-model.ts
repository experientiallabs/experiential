import type { RunEvent } from "../../../../shared.js";
import type { Delegation } from "../../crew-events.js";

export type HandoffState = "working" | "waiting" | "done" | "failed" | "stopped";
/** A hand-off's chip: what the teammate is doing, as the lead's run stands. */
export function handoffState(item: Delegation, running: boolean, approvalPending: boolean): HandoffState {
  if (item.status === "done") return "done";
  if (item.status === "failed") return "failed";
  if (!running) return "stopped";
  return approvalPending ? "waiting" : "working";
}
export function chipText(state: HandoffState, problem?: string): string {
  switch (state) {
    case "working": return "working";
    case "waiting": return "waiting on you";
    case "done": return "done";
    case "failed": return problem ? `failed: ${problem.replace(/^\d{3} \([^)]*\):\s*/, "")}` : "could not finish";
    case "stopped": return "stopped";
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
  return seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

/** The live line above the message box while a teammate works on a hand-off. */
export function exchangeLine(lead: string, teammate: string, item: Delegation, events: readonly RunEvent[]): string {
  if (item.status === "done") { const ms = callDuration(events, item.callId); return `${teammate} answered${ms !== undefined ? ` in ${durationLabel(ms)}` : ""}`; }
  if (item.status === "failed") return /time/i.test(item.problem ?? "") ? `${teammate} ran out of time` : `${teammate} could not finish`;
  return item.answer ? `${teammate} is working on it…` : `${lead} is asking ${teammate}…`;
}
