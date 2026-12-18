/**
 * A finished run as it would be saved (the draft), the local one-line summary, and the workflow the
 * user's choices make of a draft. Pure; shared with the renderer.
 */
import type { RunEvent } from "../../../shared.js";
import { actionCount, runSteps, toolCalls, WORTH_SAVING } from "./classify.js";
import { checkWorkflow, oneLine, slugify, stepNeeds } from "./format.js";
import { scrubText, scrubValue } from "./scrub.js";
import { LIMITS, type DraftStep, type Ref, type Rule, type SaveChoices, type Step, type Value, type Workflow, type WorkflowDraft, type WorkflowInput } from "./types.js";

/** The ask, then the step lines, as one line of at most 90 characters. Made locally, without a model. */
export function localSummary(ask: string, lines: readonly string[]): string {
  const first = ask.replace(/\s+/g, " ").trim().split(/(?<=[.!?])\s/)[0] ?? "";
  const cleaned = first.replace(/^(?:please|can you|could you|would you)\s+/i, "").replace(/[.!?]+$/, "").replace(/\?$/, "");
  const line = cleaned || lines.slice(0, 3).join(", then ");
  return oneLine(line.charAt(0).toUpperCase() + line.slice(1), 90) || "Saved workflow";
}

/** Values in the ask worth turning into inputs: links, email addresses and quoted text. */
export function askValues(ask: string): { name: string; value: string }[] {
  const found: { name: string; value: string }[] = [];
  const add = (base: string, value: string) => {
    if (value.length < 2 || value.length > LIMITS.inputValue || found.some((item) => item.value === value)) return;
    const name = base.slice(0, LIMITS.inputName);
    const count = found.filter((item) => item.name === name || item.name.startsWith(`${name}_`)).length;
    found.push({ name: count ? `${name}_${count + 1}`.slice(0, LIMITS.inputName) : name, value });
  };
  for (const match of ask.matchAll(/https?:\/\/[^\s)"'<>]+/g)) add("url", match[0].replace(/[.,;:]+$/, ""));
  for (const match of ask.matchAll(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g)) add("email", match[0]);
  for (const match of ask.matchAll(/["“']([^"“”'\n]{2,200})["”']/g)) {
    const words = slugify(match[1]!).split("-").filter(Boolean).slice(0, 3).join("_");
    add(/^[a-z]/.test(words) ? words : "text", match[1]!);
  }
  return found;
}

const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
/** Puts an input into a shell command as an environment variable. */
function shellWith(command: string, value: string, name: string): string {
  const quoted = new RegExp(`'${escape(value)}'|"${escape(value)}"`, "g");
  const bare = /\s/.test(value) ? `"\${${name}}"` : `\${${name}}`;
  return command.replace(quoted, `"\${${name}}"`).split(value).join(bare);
}
const usesEnv = (command: string, name: string) => new RegExp(`\\$\\{?${name}\\b`).test(command);

/** Replaces `value` by the input `name` where a step uses it whole (or, in a command, as a variable). */
function withInput(step: Step, value: string, name: string): { step: Step; used: boolean } {
  const arg: Ref = { $arg: name };
  const swap = (item: Value): Value => item === value ? arg : item;
  switch (step.kind) {
    case "shell": {
      if (!step.command.includes(value)) return { step, used: false };
      return { step: { ...step, command: shellWith(step.command, value, name) }, used: true };
    }
    case "app": {
      const args = Object.fromEntries(Object.entries(step.args).map(([key, item]) => [key, swap(item)]));
      return { step: { ...step, args }, used: Object.values(step.args).some((item) => item === value) };
    }
    case "browser": return { step: { ...step, url: swap(step.url) }, used: step.url === value };
    case "file": return { step: { ...step, path: swap(step.path), content: swap(step.content) }, used: step.path === value || step.content === value };
    case "computer": {
      const actions = step.actions.map((action) => ({ ...action, args: Object.fromEntries(Object.entries(action.args).map(([key, item]) => [key, swap(item)])) }));
      return { step: { ...step, actions }, used: step.actions.some((action) => Object.values(action.args).some((item) => item === value)) };
    }
    default: return { step, used: false };
  }
}

const strings = (step: Step): string[] => {
  switch (step.kind) {
    case "shell": return [step.command];
    case "app": return Object.values(step.args).filter((item): item is string => typeof item === "string");
    case "ai": return [step.instruction];
    case "delegate": return step.tasks.map((task) => task.task);
    case "computer": return step.actions.flatMap((action) => Object.values(action.args).filter((item): item is string => typeof item === "string"));
    default: return [];
  }
};

/** Whom the draft builder can name: the run's bot and its teammates. */
export interface DraftPeople { botId?: string; botName?: string; bots: readonly { name: string; role: string }[] }

/** The draft of a finished turn: its steps, inputs found in the ask, what each step needs, the outcome. */
export function buildDraft(events: readonly RunEvent[], people: DraftPeople): WorkflowDraft {
  const ask = events.find((event) => event.type === "run_start")?.prompt ?? "";
  const outcome = events.flatMap((event) => event.type === "text" ? [event.delta] : []).join("").trim();
  const found = runSteps(toolCalls(events)).slice(0, LIMITS.steps);
  let steps: DraftStep[] = found.map(({ call, classified, tries }, index) => {
    const step = { ...classified.step, id: `s${index + 1}` } as Step;
    const who = step.kind === "delegate"
      ? step.tasks.map((task) => people.bots.find((bot) => bot.name.toLowerCase() === task.bot.toLowerCase()) ?? { name: task.bot, role: "" })
      : undefined;
    return { step, read: classified.read, needs: [], tries, ...(call.output ? { output: scrubText(oneLine(call.output, 2_000)) } : {}), ...(who ? { who } : {}) };
  });
  const inputs: WorkflowInput[] = [];
  for (const { name, value } of askValues(ask)) {
    let used = false;
    steps = steps.map((item) => {
      const next = withInput(item.step, value, name);
      used ||= next.used;
      return { ...item, step: next.step };
    });
    if (used) inputs.push({ name, default: value });
  }
  // A later step that names a file an earlier step wrote needs that step.
  steps = steps.map((item, index) => {
    const needs = new Set(stepNeeds(item.step));
    for (const earlier of steps.slice(0, index)) {
      if (earlier.step.kind !== "file" || typeof earlier.step.path !== "string") continue;
      const base = earlier.step.path.split(/[\\/]/).pop() ?? "";
      if (base.length >= 3 && strings(item.step).some((text) => text.includes(base))) needs.add(earlier.step.id);
    }
    return { ...item, needs: [...needs] };
  });
  const actions = actionCount(found);
  const summary = localSummary(ask, steps.map((item) => item.step.label));
  return scrubValue({
    ask: oneLine(ask, 2_000), summary, name: slugify(summary.split(" ").slice(0, 5).join(" ")) || "workflow",
    inputs, steps, outcome: outcome.slice(0, 8_000), actions, worth: actions >= WORTH_SAVING,
    ...(people.botId && people.botName ? { madeBy: { botId: people.botId, name: people.botName } } : {}),
  });
}

/** Step ids that must go with `skipped`: the skipped ones and every step that needs one of them. */
export function withDependents(steps: readonly DraftStep[], skipped: Iterable<string>): Set<string> {
  const out = new Set(skipped);
  for (const item of steps) if (item.needs.some((id) => out.has(id))) out.add(item.step.id);
  return out;
}

const mapRule = (rule: Rule, ids: Map<string, string>): Rule => ({ ...rule, step: ids.get(rule.step) ?? rule.step });
const mapValue = (value: Value, ids: Map<string, string>, args: Map<string, string>): Value => {
  if (typeof value === "string") return value;
  if ("$step" in value) return { ...value, $step: ids.get(value.$step) ?? value.$step };
  return { $arg: args.get(value.$arg) ?? value.$arg };
};
/** A step with its own id, step refs and input refs renamed. */
export function renameRefs(step: Step, ids: Map<string, string>, args: Map<string, string> = new Map()): Step {
  const base = {
    ...step, id: ids.get(step.id) ?? step.id,
    ...(step.when ? { when: { ...step.when, decide: ids.get(step.when.decide) ?? step.when.decide } } : {}),
    ...(step.check?.rule ? { check: { ...step.check, rule: mapRule(step.check.rule, ids) } } : {}),
  } as Step;
  switch (base.kind) {
    case "shell": {
      let command = base.command;
      for (const [from, to] of args) command = command.replace(new RegExp(`\\$\\{${from}\\}|\\$${from}\\b`, "g"), `\${${to}}`);
      return { ...base, command };
    }
    case "app": return { ...base, args: Object.fromEntries(Object.entries(base.args).map(([key, item]) => [key, mapValue(item, ids, args)])) };
    case "browser": return { ...base, url: mapValue(base.url, ids, args) };
    case "file": return { ...base, path: mapValue(base.path, ids, args), content: mapValue(base.content, ids, args) };
    case "ai": return base.input ? { ...base, input: mapValue(base.input, ids, args) as Ref } : base;
    case "computer": return { ...base, actions: base.actions.map((action) => ({ ...action, args: Object.fromEntries(Object.entries(action.args).map(([key, item]) => [key, mapValue(item, ids, args)])) })) };
    case "decide": return { ...base, cases: base.cases.map((item) => item.rules ? { ...item, rules: item.rules.map((rule) => mapRule(rule, ids)) } : item) };
    default: return base;
  }
}

/** The workflow a draft and the user's choices make, checked and scrubbed. `name` is not yet made unique. */
export function workflowFrom(choices: SaveChoices, now = Date.now()): Workflow {
  const { draft } = choices;
  if (!draft || !Array.isArray(draft.steps)) throw new Error("This run has nothing to save yet.");
  const skipped = withDependents(draft.steps, (choices.skip ?? []).slice(0, 60));
  const kept = draft.steps.filter((item) => !skipped.has(item.step.id));
  if (!kept.length) throw new Error("This run has nothing to save yet.");
  const ids = new Map(kept.map((item, index) => [item.step.id, `s${index + 1}`]));
  const chosen = choices.inputs ?? draft.inputs;
  const args = new Map(draft.inputs.map((input, index) => [input.name, chosen[index]?.name ?? input.name]));
  const steps = kept.map((item) => {
    const limit = choices.timeouts?.[item.step.id];
    return renameRefs(limit === undefined ? item.step : { ...item.step, timeoutSeconds: limit }, ids, args);
  });
  const inputs = draft.inputs.map((input, index) => ({ ...input, ...chosen[index] }))
    .filter((input) => steps.some((step) => JSON.stringify(step).includes(`"$arg":"${input.name}"`) || (step.kind === "shell" && usesEnv(step.command, input.name))));
  const summary = (choices.summary ?? draft.summary).trim() || draft.summary;
  return checkWorkflow(scrubValue({
    version: 1, name: slugify(choices.name?.trim() || summary.split(" ").slice(0, 5).join(" ")) || draft.name || "workflow", summary, inputs, steps,
    ...(draft.madeBy ? { madeBy: draft.madeBy } : {}), createdAt: now, updatedAt: now,
  }));
}
