import type { RunEvent } from "../../../../shared.js";

type RunEndStatus = Extract<RunEvent, { type: "run_end" }>["status"];
type TodoItem = Extract<RunEvent, { type: "todo" }>["items"][number];

export type PlanState = "running" | "stopped" | "failed" | "done" | "not_finished";
export type PlanStepState = "in_progress" | "done" | "failed" | "not_finished" | "todo";

export const PLAN_STATE_WORDS: Record<PlanState, string> = { running: "Running", stopped: "Stopped", failed: "Failed", done: "Done", not_finished: "Not finished" };
export const PLAN_STEP_WORDS: Record<PlanStepState, string> = { in_progress: "In progress", done: "Done", failed: "Failed", not_finished: "Not finished", todo: "To do" };

export interface PlanView { state: PlanState; done: number; total: number; steps: { content: string; state: PlanStepState }[] }

/** The plan card's state from the bot's latest task list and how its turn ended. */
export function planView(items: readonly TodoItem[], running: boolean, status: RunEndStatus | undefined): PlanView {
  const done = items.filter((item) => item.status === "completed").length;
  const state: PlanState = running ? "running" : done === items.length ? "done"
    : status === "aborted" ? "stopped" : status === "error" ? "failed" : "not_finished";
  const steps = items.map((item) => {
    if (item.status === "completed") return { content: item.content, state: "done" as const };
    if (running) return { content: item.content, state: item.status === "in_progress" ? "in_progress" as const : "todo" as const };
    if (item.status === "in_progress") return { content: item.content, state: state === "failed" ? "failed" as const : "not_finished" as const };
    return { content: item.content, state: "not_finished" as const };
  });
  return { state, done, total: items.length, steps };
}
