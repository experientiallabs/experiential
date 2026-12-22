import { describe, expect, it } from "vitest";
import { applyEdit, fixApplies, keepFix } from "./edit.js";
import { checkWorkflow } from "./format.js";
import type { Workflow } from "./types.js";

const make = (): Workflow => checkWorkflow({ version: 1, name: "inbox", summary: "Sort the inbox", inputs: [], steps: [
  { id: "s1", label: "Read", kind: "app", app: "Gmail", tool: "gmail_list_messages", args: {} },
  { id: "s2", label: "Kind", kind: "decide", question: "What is it?", cases: [{ name: "sales" }] },
  { id: "s3", label: "Reply", kind: "ai", instruction: "Reply", when: { decide: "s2", case: "sales" } },
  { id: "s4", label: "Archive", kind: "shell", command: "archive" },
] });

describe("workflow edits", () => {
  it("adds a case with its steps right after the decision's branches", () => {
    const { workflow } = applyEdit(make(), "add_case", { decide: "s2", case: "support", steps: [{ kind: "app", label: "Issue", app: "Linear", tool: "linear_create_issue", args: { title: { $step: "s1" } } }] });
    const checked = checkWorkflow(workflow);
    expect(checked.steps.map((step) => step.id)).toEqual(["s1", "s2", "s3", "s5", "s4"]);
    expect(checked.steps[3]).toMatchObject({ when: { decide: "s2", case: "support" } });
  });
  it("removes a case with its steps, sets rules and checks", () => {
    let workflow = applyEdit(make(), "add_case", { decide: "s2", case: "spam", steps: [] }).workflow;
    workflow = applyEdit(workflow, "remove_case", { decide: "s2", case: "sales" }).workflow;
    expect(workflow.steps.map((step) => step.id)).toEqual(["s1", "s2", "s4"]);
    workflow = applyEdit(workflow, "set_when", { decide: "s2", case: "spam", when: { step: "s1", op: "contains", value: "unsubscribe" } }).workflow;
    expect(workflow.steps[1]).toMatchObject({ cases: [{ name: "spam", rules: [{ step: "s1", op: "contains" }] }] });
    workflow = applyEdit(workflow, "set_when", { step: "s4", when: { op: "exists" } }).workflow;
    expect(workflow.steps[2]!.check?.rule).toEqual({ step: "s4", op: "exists" });
    expect(() => applyEdit(workflow, "remove_case", { decide: "s2", case: "spam" })).toThrow(/at least one case/);
    expect(() => applyEdit(workflow, "add_case", { decide: "s1", case: "x" })).toThrow(/not a decide step/);
  });
  it("adds a decision, replaces and removes steps", () => {
    let workflow = applyEdit(make(), "add_decide", { question: "Urgent?", cases: ["yes", "no"], after: "s4" }).workflow;
    expect(checkWorkflow(workflow).steps.at(-1)).toMatchObject({ kind: "decide", id: "s5" });
    workflow = applyEdit(workflow, "replace_step", { step: "s4", with: { kind: "shell", command: "archive --all" } }).workflow;
    expect(workflow.steps[3]).toMatchObject({ id: "s4", label: "Archive", command: "archive --all" });
    workflow = applyEdit(workflow, "remove_step", { step: "s2" }).workflow;
    expect(workflow.steps.map((step) => step.id)).toEqual(["s1", "s4", "s5"]);
  });
  it("keeps a fix: a new command, or the bot's instruction", () => {
    expect(keepFix(make(), "s4", { command: "archive -f" }).steps[3]).toMatchObject({ command: "archive -f" });
    expect(keepFix(make(), "s1", { instruction: "Use the search tool" }).steps[0]).toMatchObject({ kind: "ai", judgement: true });
    expect(() => keepFix(make(), "s1", {})).toThrow(/did not say/);
    // A command fix on a step that is not a shell step cannot be kept, so the card does not offer it.
    expect(fixApplies({ kind: "ai" }, { command: "ls" })).toBe(false);
    expect(fixApplies({ kind: "shell" }, { command: "ls" })).toBe(true);
    expect(fixApplies({ kind: "computer" }, { instruction: "Click OK" })).toBe(true);
  });
});
