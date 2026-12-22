/**
 * Changes to a saved workflow a bot asks for (`workflow_edit`) or the run card offers (add a path
 * for a case, keep a fix). Each is a pure function of the workflow; the store records the undo.
 */
import { checkStep, nextStepId, oneLine, stepNeeds } from "./format.js";
import { LIMITS, type DecideCase, type Rule, type Step, type Workflow } from "./types.js";

export const EDIT_ACTIONS = ["add_case", "remove_case", "set_when", "add_decide", "add_steps", "replace_step", "remove_step", "undo"] as const;
export type EditAction = typeof EDIT_ACTIONS[number];

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

function decideOf(workflow: Workflow, id: unknown): Extract<Step, { kind: "decide" }> {
  const step = workflow.steps.find((item) => item.id === id);
  if (!step || step.kind !== "decide") throw new Error(`${String(id)} is not a decide step of ${workflow.name}.`);
  return step;
}
function caseName(value: unknown): string {
  if (typeof value !== "string" || !value.trim() || value.length > 40) throw new Error("Name the case in up to 40 characters.");
  return oneLine(value, 40);
}

/** New steps for a workflow: each gets a free id (earlier ones in the same list count as taken). */
export function newSteps(workflow: Workflow, steps: unknown, extra: Partial<Step> = {}): Step[] {
  if (!Array.isArray(steps) || steps.length > LIMITS.editSteps) throw new Error(`Give up to ${LIMITS.editSteps} steps.`);
  const taken = [...workflow.steps];
  return steps.map((value) => {
    if (!isRecord(value)) throw new Error("A step must be an object.");
    const step = checkStep({ label: typeof value.label === "string" && value.label ? value.label : "Step", ...value, ...extra, id: nextStepId(taken) });
    taken.push(step);
    return step;
  });
}

/** Where steps of a decide's branches end: after the decide step and every step following one of its cases. */
function branchEnd(workflow: Workflow, decideId: string): number {
  let end = workflow.steps.findIndex((step) => step.id === decideId);
  workflow.steps.forEach((step, index) => { if (step.when?.decide === decideId) end = Math.max(end, index); });
  return end + 1;
}

/** A step and every step that needs it, transitively. */
function dependents(workflow: Workflow, ids: Set<string>): Set<string> {
  const out = new Set(ids);
  for (const step of workflow.steps) {
    if (stepNeeds(step).some((id) => out.has(id)) || (step.when && out.has(step.when.decide))) out.add(step.id);
  }
  return out;
}

/** Adds (or extends) a case of a decide step, with the steps to run when it is taken. */
export function addCase(workflow: Workflow, decideId: string, name: string, steps: unknown, rules?: Rule[]): Workflow {
  const decide = decideOf(workflow, decideId);
  const label = caseName(name);
  if (!decide.cases.some((item) => item.name === label)) {
    if (decide.cases.length >= LIMITS.cases) throw new Error(`A decide step has at most ${LIMITS.cases} cases.`);
    decide.cases.push({ name: label, ...(rules?.length ? { rules } : {}) });
  }
  const added = newSteps(workflow, steps ?? [], { when: { decide: decide.id, case: label } });
  workflow.steps.splice(branchEnd(workflow, decide.id), 0, ...added);
  return workflow;
}

/** Removes a case and the steps that only run for it. */
export function removeCase(workflow: Workflow, decideId: string, name: string): Workflow {
  const decide = decideOf(workflow, decideId);
  if (!decide.cases.some((item) => item.name === name)) throw new Error(`${decide.id} has no case "${name}".`);
  if (decide.cases.length === 1) throw new Error("A decide step keeps at least one case. Remove the step instead.");
  decide.cases = decide.cases.filter((item) => item.name !== name);
  if (decide.otherwise === name) delete decide.otherwise;
  const gone = dependents(workflow, new Set(workflow.steps.filter((step) => step.when?.decide === decide.id && step.when.case === name).map((step) => step.id)));
  workflow.steps = workflow.steps.filter((step) => !gone.has(step.id));
  return workflow;
}

/** Sets the rule that takes a case, or a step's "done when" rule. */
export function setWhen(workflow: Workflow, args: { decide?: unknown; case?: unknown; step?: unknown; when?: unknown }): Workflow {
  if (!isRecord(args.when)) throw new Error("Give the rule as when: { step, path, op, value }.");
  if (args.decide !== undefined) {
    const decide = decideOf(workflow, args.decide);
    const name = caseName(args.case);
    const probe = checkStep({ id: "s999", label: "probe", kind: "decide", question: "probe", cases: [{ name, rules: [args.when] }] }) as Extract<Step, { kind: "decide" }>;
    const rules = probe.cases[0]!.rules!;
    const existing = decide.cases.find((item) => item.name === name);
    if (existing) existing.rules = rules; else decide.cases.push({ name, rules } satisfies DecideCase);
    return workflow;
  }
  const step = workflow.steps.find((item) => item.id === args.step);
  if (!step) throw new Error("Name the decide step and case, or the step whose check this is.");
  const probe = checkStep({ id: "s999", label: "probe", kind: "ai", instruction: "probe", check: { rule: { step: step.id, ...args.when } } });
  step.check = { ...step.check, rule: probe.check!.rule! };
  return workflow;
}

/** Adds a decide step after `after` (or at the end), with its first cases and no steps yet. */
export function addDecide(workflow: Workflow, question: unknown, cases: unknown, after?: unknown): Workflow {
  const list = Array.isArray(cases) ? cases.map((item) => isRecord(item) ? item : { name: item }) : [];
  const [step] = newSteps(workflow, [{ kind: "decide", label: `Decide: ${typeof question === "string" ? oneLine(question, 70) : ""}`, question, cases: list }]);
  const at = after === undefined ? workflow.steps.length : workflow.steps.findIndex((item) => item.id === after) + 1;
  if (at <= 0) throw new Error(`There is no step ${String(after)}.`);
  workflow.steps.splice(at, 0, step!);
  return workflow;
}

export function addSteps(workflow: Workflow, steps: unknown, after?: unknown): Workflow {
  const added = newSteps(workflow, steps);
  const at = after === undefined ? workflow.steps.length : workflow.steps.findIndex((item) => item.id === after) + 1;
  if (at <= 0) throw new Error(`There is no step ${String(after)}.`);
  workflow.steps.splice(at, 0, ...added);
  return workflow;
}

/** Replaces one step, keeping its id and its case. */
export function replaceStep(workflow: Workflow, id: unknown, value: unknown): Workflow {
  const index = workflow.steps.findIndex((item) => item.id === id);
  if (index < 0) throw new Error(`There is no step ${String(id)}.`);
  if (!isRecord(value)) throw new Error("Give the new step as an object.");
  const old = workflow.steps[index]!;
  workflow.steps[index] = checkStep({ label: old.label, ...value, id: old.id, ...(old.when ? { when: old.when } : {}) });
  return workflow;
}

export function removeStep(workflow: Workflow, id: unknown): Workflow {
  if (!workflow.steps.some((item) => item.id === id)) throw new Error(`There is no step ${String(id)}.`);
  const gone = dependents(workflow, new Set([String(id)]));
  if (gone.size === workflow.steps.length) throw new Error("A workflow keeps at least one step. Remove the workflow instead.");
  workflow.steps = workflow.steps.filter((step) => !gone.has(step.id));
  return workflow;
}

/** Whether `keepFix` can apply a fix to this step: a command replaces a shell step's; an instruction replaces any step. */
export function fixApplies(step: Pick<Step, "kind">, fix: { command?: string; instruction?: string }): boolean {
  return (step.kind === "shell" && !!fix.command) || !!fix.instruction;
}

/** The fix a run recovered with, kept in place of the step that failed. */
export function keepFix(workflow: Workflow, id: string, fix: { command?: string; instruction?: string }): Workflow {
  const step = workflow.steps.find((item) => item.id === id);
  if (!step) throw new Error(`There is no step ${id} any more.`);
  if (!fixApplies(step, fix)) throw new Error("The run did not say what it changed.");
  if (step.kind === "shell" && fix.command) return replaceStep(workflow, id, { ...step, command: fix.command });
  if (fix.instruction) return replaceStep(workflow, id, { kind: "ai", label: step.label, instruction: `${fix.instruction}\n\nThis replaces: ${step.label}.`, ...(step.check ? { check: step.check } : {}) });
  throw new Error("The run did not say what it changed.");
}

/** What one `workflow_edit` call changes, in words for the undo. */
export function applyEdit(workflow: Workflow, action: EditAction, args: Record<string, unknown>): { workflow: Workflow; label: string } {
  switch (action) {
    case "add_case": return { workflow: addCase(workflow, String(args.decide), caseName(args.case), args.steps ?? []), label: `Removed the "${String(args.case)}" path.` };
    case "remove_case": return { workflow: removeCase(workflow, String(args.decide), caseName(args.case)), label: `Restored the "${String(args.case)}" path.` };
    case "set_when": return { workflow: setWhen(workflow, args), label: "Restored the earlier rule." };
    case "add_decide": return { workflow: addDecide(workflow, args.question, args.cases, args.after), label: "Removed the new decision." };
    case "add_steps": return { workflow: addSteps(workflow, args.steps, args.after), label: "Removed the added steps." };
    case "replace_step": return { workflow: replaceStep(workflow, args.step, args.with), label: `Restored ${String(args.step)}.` };
    case "remove_step": return { workflow: removeStep(workflow, args.step), label: `Restored ${String(args.step)}.` };
    case "undo": throw new Error("Undo is not a change.");
  }
}
