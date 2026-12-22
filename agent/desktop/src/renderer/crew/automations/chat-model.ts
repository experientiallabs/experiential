/** What the transcript shows for a turn an automation started: pure, so it is tested without React. */
import type { AutomationRun, AutomationsSnapshot, GoalRun } from "../../../main/crew/automations/types.js";
import type { Turn } from "../../../shared.js";
import { promptOf, replyText } from "../chat/message-model.js";
import { goalOfTurn } from "./logic.js";

/** The reply an unattended run gives when there is nothing to report (the engine's own prompt asks for it). */
const NOTHING_NEW = "NOTHING NEW";
/** A finished unattended turn that only said "NOTHING NEW": the transcript leaves it out. */
export function nothingNew(turn: Turn, running: boolean): boolean {
  return !running && replyText(turn.events).trim() === NOTHING_NEW && /\bNobody is watching this (run|turn)\b/.test(promptOf(turn).text);
}

export type RunPromptView =
  /** C-086: a note row instead of a bubble: a wait or check-back follow-up, or work picked up again. */
  | { kind: "note"; key: "autoChat.followingUpWait" | "autoChat.checkingBack" | "autoChat.pickedUpRestart" | "autoChat.pickedUpLost"; label: string }
  /** A later turn of a goal: the same request again, so a quiet line says which turn. */
  | { kind: "goal-turn"; turn: number }
  /** C-080 / C-081: a task bubble saying where the work came from. */
  | { kind: "task"; key: "autoChat.webhookTask" | "autoChat.taskFrom" | "autoChat.routine" | "autoChat.workUntilDone"; source: string; body: string; payload: boolean };

/** The run an automation started for this turn, and the goal it belongs to (even while its first turn still works). */
export function runOfTurn(snapshot: AutomationsSnapshot, turnId: string): { run?: AutomationRun; goal?: GoalRun } {
  const run = snapshot.runs.find((entry) => entry.runId === turnId);
  const goal = goalOfTurn(snapshot.goals, turnId) ?? (run?.cause === "goal" ? snapshot.goals.find((entry) => entry.id === run.automationId) : undefined);
  return { ...(run ? { run } : {}), ...(goal ? { goal } : {}) };
}

/** The request's own words: the automation's instructions when it still exists, else the prompt's body. */
function bodyOf(snapshot: AutomationsSnapshot, run: AutomationRun, prompt: string): string {
  const automation = snapshot.automations.find((entry) => entry.id === run.automationId);
  if (automation) return automation.instructions;
  // An automation prompt opens with one line naming it and why it ran; the instructions follow.
  return prompt.split("\n\n")[1]?.trim() || run.name;
}

export function runPromptView(snapshot: AutomationsSnapshot, turnId: string, prompt: string): RunPromptView | null {
  const { run, goal } = runOfTurn(snapshot, turnId);
  if (!run) return null;
  if (run.cause === "wait") return { kind: "note", key: "autoChat.followingUpWait", label: run.name };
  if (run.cause === "check-back") return { kind: "note", key: "autoChat.checkingBack", label: run.name };
  if (run.pickedUp) return { kind: "note", key: run.pickedUp === "restart" ? "autoChat.pickedUpRestart" : "autoChat.pickedUpLost", label: run.name };
  if (goal) {
    const index = goal.runIds.includes(turnId) ? goal.runIds.indexOf(turnId) : goal.runIds.length;
    if (index > 0) return { kind: "goal-turn", turn: index + 1 };
    // A goal the person started in chat reads as their own words; one a routine started names the routine.
    if (!goal.automationId) return { kind: "task", key: "autoChat.workUntilDone", source: "", body: goal.goal, payload: false };
    const routine = snapshot.automations.find((entry) => entry.id === goal.automationId);
    return { kind: "task", key: "autoChat.routine", source: routine?.name ?? goal.goal.slice(0, 60), body: routine?.instructions ?? goal.goal, payload: false };
  }
  const body = bodyOf(snapshot, run, prompt);
  const payload = run.hasPayload === true;
  if (run.cause === "webhook") return { kind: "task", key: "autoChat.webhookTask", source: run.name, body, payload };
  if (run.cause === "app") {
    const app = run.source ?? snapshot.automations.find((entry) => entry.id === run.automationId)?.app?.connectorName ?? run.name;
    return { kind: "task", key: "autoChat.taskFrom", source: app, body, payload };
  }
  return { kind: "task", key: "autoChat.routine", source: run.name, body, payload };
}
