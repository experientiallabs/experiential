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
/** A hand-off's status word, in sentence case. A failure's reason is shown behind Details, never in the chip. */
export function chipText(state: HandoffState): string {
  switch (state) {
    case "queued": return t("teams.handoff.queued");
    case "working": return t("teams.handoff.working");
    case "waiting": return t("teams.handoff.waiting");
    case "asking": return t("teams.handoff.asking");
    case "answer": return t("teams.handoff.answer");
    case "done": return t("teams.handoff.done");
    case "failed": return t("teams.handoff.couldNotFinishShort");
    case "stopped": return t("teams.handoff.stopped");
  }
}

/** A teammate's reply as shown: without a bare "(no answer)" line, which only says there is nothing to show. */
export function shownAnswer(reply: string): string {
  return reply.split("\n").filter((line) => !/^\s*[*_`>]*\s*\(no answer\)\s*[*_`.]*\s*$/i.test(line)).join("\n").trim();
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

/**
 * Per task of one subagent call, the answer the lead itself gave that teammate later in the same turn:
 * a later call that hands the same teammate a task with `answer` (its own pick for the teammate's question).
 */
export function leadAnswers(events: readonly RunEvent[], callId: string): (string | undefined)[] {
  const calls = events.filter((event): event is Extract<RunEvent, { type: "tool_start" }> => event.type === "tool_start" && event.name === "subagent");
  const at = calls.findIndex((event) => event.id === callId);
  if (at < 0) return [];
  const tasksOf = (event: (typeof calls)[number]) => (Array.isArray(event.args.tasks) ? event.args.tasks : []) as { agent?: unknown; answer?: unknown }[];
  const later = calls.slice(at + 1).flatMap(tasksOf);
  return tasksOf(calls[at]!).map((task) => {
    const agent = typeof task.agent === "string" ? task.agent.toLowerCase() : "";
    const answer = later.find((entry) => typeof entry.agent === "string" && entry.agent.toLowerCase() === agent && typeof entry.answer === "string" && entry.answer.trim())?.answer;
    return agent && typeof answer === "string" ? answer.trim() : undefined;
  });
}
