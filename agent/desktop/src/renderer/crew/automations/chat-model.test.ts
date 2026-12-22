import { expect, it } from "vitest";
import type { AutomationRun, AutomationsSnapshot, GoalRun } from "../../../main/crew/automations/types.js";
import { runPromptView } from "./chat-model.js";
import { goalsOf } from "./GoalsPanel.js";

const chat = { kind: "bot" as const, id: "a" };
const run = (change: Partial<AutomationRun>): AutomationRun => ({ id: "r", automationId: "1", name: "Leads", chat, cause: "schedule", dueAt: 0, status: "done", runId: "turn-1", ...change });
const goal = (change: Partial<GoalRun>): GoalRun => ({ id: "g", chat, conversationId: "c-a", goal: "Tidy the notes", status: "done", budget: { maxTurns: 20, maxCredits: 200, maxMinutes: 120 },
  turns: 1, credits: 2, startedAt: 0, runIds: [], ...change });
function snapshot(runs: AutomationRun[], goals: GoalRun[] = [], automations: Partial<AutomationsSnapshot["automations"][number]>[] = []): AutomationsSnapshot {
  return { runs, goals, automations: automations as AutomationsSnapshot["automations"], waits: [], appEvents: [] } as unknown as AutomationsSnapshot;
}
const prompt = "Automation \"Leads\" (by a webhook call, due today 9:00 AM).\n\nDraft a follow-up.\n\nNobody is watching this run.";

it("reads a webhook run as a webhook task with its payload, and other runs as routines", () => {
  expect(runPromptView(snapshot([run({ cause: "webhook", hasPayload: true })]), "turn-1", prompt))
    .toEqual({ kind: "task", key: "autoChat.webhookTask", source: "Leads", body: "Draft a follow-up.", payload: true });
  expect(runPromptView(snapshot([run({})], [], [{ id: "1", instructions: "Summarize my inbox." }]), "turn-1", prompt))
    .toEqual({ kind: "task", key: "autoChat.routine", source: "Leads", body: "Summarize my inbox.", payload: false });
  expect(runPromptView(snapshot([run({ cause: "app", source: "GitHub", hasPayload: true })]), "turn-1", prompt)).toMatchObject({ key: "autoChat.taskFrom", source: "GitHub", payload: true });
  expect(runPromptView(snapshot([run({})]), "someone-else", prompt)).toBeNull();
});

it("turns follow-ups and picked-up work into note rows", () => {
  expect(runPromptView(snapshot([run({ cause: "wait", name: "the build finishes" })]), "turn-1", "")).toEqual({ kind: "note", key: "autoChat.followingUpWait", label: "the build finishes" });
  expect(runPromptView(snapshot([run({ cause: "check-back" })]), "turn-1", "")).toMatchObject({ kind: "note", key: "autoChat.checkingBack" });
  expect(runPromptView(snapshot([run({ cause: "retry", pickedUp: "restart" })]), "turn-1", "")).toMatchObject({ kind: "note", key: "autoChat.pickedUpRestart" });
});

it("shows a chat goal's first turn as the person's goal and later turns as a quiet line, even while the first still works", () => {
  const working = goal({ status: "working", runIds: [] });
  expect(runPromptView(snapshot([run({ cause: "goal", automationId: "g" })], [working]), "turn-1", "Goal: Tidy the notes"))
    .toEqual({ kind: "task", key: "autoChat.workUntilDone", source: "", body: "Tidy the notes", payload: false });
  const later = goal({ runIds: ["turn-1", "turn-2"] });
  expect(runPromptView(snapshot([run({ cause: "goal", automationId: "g", runId: "turn-2" })], [later]), "turn-2", "")).toEqual({ kind: "goal-turn", turn: 2 });
});

it("splits a chat's goals into shown and dismissed, newest first", () => {
  const goals = [goal({ id: "1", startedAt: 1 }), goal({ id: "2", startedAt: 3, dismissed: true }), goal({ id: "3", startedAt: 2 }), goal({ id: "4", chat: { kind: "bot", id: "b" } })];
  const { shown, dismissed } = goalsOf(goals, chat);
  expect(shown.map((entry) => entry.id)).toEqual(["3", "1"]);
  expect(dismissed.map((entry) => entry.id)).toEqual(["2"]);
});

it("leaves out an unattended turn that only said NOTHING NEW (GP-20)", async () => {
  const { nothingNew } = await import("./chat-model.js");
  const turn = (prompt: string, reply: string) => ({ id: "r", index: 0, events: [
    { seq: 1, ts: 0, type: "run_start", runId: "r", model: "m", prompt, attachments: [], restored: false },
    { seq: 2, ts: 0, type: "text", delta: reply },
  ] }) as never;
  expect(nothingNew(turn("Automation \"A\".\n\nNobody is watching this run.", "NOTHING NEW"), false)).toBe(true);
  expect(nothingNew(turn("Automation \"A\".\n\nNobody is watching this run.", "NOTHING NEW"), true)).toBe(false);
  expect(nothingNew(turn("Hello", "NOTHING NEW"), false)).toBe(false);
  expect(nothingNew(turn("Automation \"A\".\n\nNobody is watching this run.", "One new item."), false)).toBe(false);
});
