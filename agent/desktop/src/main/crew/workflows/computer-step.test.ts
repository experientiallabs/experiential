import { describe, expect, it } from "vitest";
import { buildDraft, workflowFrom } from "./draft.js";
import { actionLine, checkWorkflow } from "./format.js";
import { computerProgress, WorkflowRunner } from "./runner.js";
import { WorkflowStore } from "./store.js";
import { memoryFiles, turnEvents } from "./testing.js";
import { RUN_HEADER, type RunRecord } from "./types.js";

const people = { botId: "b1", botName: "Ada", bots: [] };

describe("computer steps", () => {
  it("folds desktop actions in a row into one step, leaves looks out and never names typed text", () => {
    const draft = buildDraft(turnEvents("File the receipt in Expenses", [
      { name: "computer_screenshot", args: {} },
      { name: "computer_open_app", args: { name: "Expenses" } },
      { name: "computer_click", args: { target: "New receipt" } },
      { name: "computer_type", args: { text: "my secret note", target: "Note" } },
      { name: "computer_key", args: { keys: "cmd+s" } },
      { name: "bash", args: { command: "ls ~/Receipts && mv a.pdf done/" } },
    ]), people);
    expect(draft.steps.map((item) => item.step.kind)).toEqual(["computer", "shell"]);
    const step = draft.steps[0]!.step;
    if (step.kind !== "computer") throw new Error("not a computer step");
    expect(step.actions.map((action) => action.tool)).toEqual(["computer_open_app", "computer_click", "computer_type", "computer_key"]);
    expect(step.label).toBe("On the computer: open Expenses, click New receipt, type text, and 1 more");
    expect(step.label).not.toContain("secret");
    expect(actionLine(step.actions[2]!)).toBe("type text");
    expect(workflowFrom({ draft }).steps[0]).toMatchObject({ kind: "computer" });
  });

  it("holds at most 24 actions per step", () => {
    const calls = Array.from({ length: 30 }, (_, index) => ({ name: "computer_click", args: { target: `Button ${index}` } }));
    const draft = buildDraft(turnEvents("Click through", calls), people);
    expect(draft.steps.map((item) => item.step.kind === "computer" ? item.step.actions.length : 0)).toEqual([24, 6]);
    expect(() => checkWorkflow({ version: 1, name: "x", summary: "x", inputs: [], steps: [{ id: "s1", label: "x", kind: "computer", actions: calls.map((call) => ({ tool: call.name, args: call.args })) }] })).toThrow(/1 to 24/);
    expect(() => checkWorkflow({ version: 1, name: "x", summary: "x", inputs: [], steps: [{ id: "s1", label: "x", kind: "computer", actions: [{ tool: "bash", args: {} }] }] })).toThrow(/must be one of/);
  });

  it("hands the actions to find before acting, and records how far they got", async () => {
    let now = 1_000_000;
    const store = new WorkflowStore(memoryFiles(), () => now);
    const runner = new WorkflowRunner({ store, now: () => now, changed: (_run: RunRecord) => {} });
    await store.save(checkWorkflow({ version: 1, name: "receipt", summary: "File a receipt", inputs: [], steps: [
      { id: "s1", label: "On the computer", kind: "computer", actions: [
        { tool: "computer_open_app", args: { name: "Expenses" } }, { tool: "computer_click", args: { target: "New receipt" } }, { tool: "computer_key", args: { keys: "cmd+s" } },
      ] },
    ] }), true);
    const first = await runner.start("receipt", {}, { conversationId: "c1", botId: "b1" });
    expect(first).toContain("Do these 3 actions on the computer in order");
    expect(first).toContain("find its target");
    expect(first).toContain('1. computer_open_app {"name":"Expenses"}');
    expect(first).toContain('"actions_done"');
    const token = RUN_HEADER.exec(first)![1]!;
    now += 1_000;
    const done = await runner.resume(token, '{"steps":[{"id":"s1","ok":true,"actions_done":1,"missed":{"action":2,"why":"No New receipt button"}}]}');
    expect(done).toContain("finished");
    expect((await store.run(token))!.steps[0]).toMatchObject({ state: "done", progress: { done: 1, total: 3, stoppedAt: { action: 2, why: "No New receipt button" } } });
  });

  it("counts every action done when the bot reports no progress", () => {
    expect(computerProgress(4, { ok: true })).toEqual({ done: 4, total: 4 });
    expect(computerProgress(4, { ok: false, missed: { action: 3, why: "gone" } })).toEqual({ done: 2, total: 4, stoppedAt: { action: 3, why: "gone" } });
    expect(computerProgress(4, { ok: true, actionsDone: 9 })).toEqual({ done: 4, total: 4 });
  });
});
