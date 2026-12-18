/**
 * The saved-workflow format: checking a workflow read from disk, the renderer or a bot, names,
 * and the one plain line each step shows. Pure; shared with the renderer.
 */
import { COMPUTER_ACTION_TOOLS, LIMITS, PROGRAM_LANGUAGES, type Check, type ComputerAction, type ComputerActionTool, type ProgramLanguage, type DecideCase, type DelegateTask, type Ref, type Rule, type RuleOp, type Step, type Value, type Workflow, type WorkflowInput } from "./types.js";

export const WORKFLOW_NAME = /^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$/;
export const INPUT_NAME = /^[a-z][a-z0-9_]{0,39}$/;
const STEP_ID = /^s[1-9][0-9]{0,2}$/;
const RULE_OPS: readonly RuleOp[] = ["exists", "eq", "ne", "gt", "lt", "contains"];

/** Lowercase letters, digits and hyphens, at most 64; empty when nothing usable is left. */
export function slugify(text: string): string {
  return text.toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, LIMITS.nameLength).replace(/-+$/, "");
}

/** A name not in `taken`: `base`, `base-2`, `base-3`, ... */
export function uniqueName(base: string, taken: ReadonlySet<string>): string {
  const root = slugify(base) || "workflow";
  if (!taken.has(root)) return root;
  for (let n = 2; ; n += 1) {
    const candidate = `${root.slice(0, LIMITS.nameLength - String(n).length - 1)}-${n}`;
    if (!taken.has(candidate)) return candidate;
  }
}

/** One line, at most `max` characters, with an ellipsis when cut. */
export function oneLine(text: string, max: number): string {
  const line = text.replace(/\s+/g, " ").trim();
  return line.length > max ? `${line.slice(0, max - 1).trimEnd()}…` : line;
}

class FormatError extends Error {}
const fail = (message: string): never => { throw new FormatError(message); };
const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
function text(value: unknown, what: string, max: number, optional?: false): string;
function text(value: unknown, what: string, max: number, optional: true): string | undefined;
function text(value: unknown, what: string, max: number, optional = false): string | undefined {
  if (value === undefined && optional) return undefined;
  if (typeof value !== "string") return fail(`${what} must be text.`);
  if (value.length > max) return fail(`${what} is longer than ${max} characters.`);
  return value;
}

function ref(value: unknown, what: string): Ref {
  if (!isRecord(value)) return fail(`${what} must be a reference.`);
  if (typeof value.$arg === "string") return { $arg: text(value.$arg, what, LIMITS.inputName) };
  if (typeof value.$step === "string") {
    const path = text(value.path, `${what} path`, 200, true);
    return { $step: text(value.$step, what, 8), ...(path ? { path } : {}) };
  }
  return fail(`${what} must name an input ($arg) or a step ($step).`);
}
const val = (value: unknown, what: string, max = 100_000): Value => typeof value === "string" ? text(value, what, max) : ref(value, what);

function rule(value: unknown, what: string): Rule {
  if (!isRecord(value)) return fail(`${what} must be a rule.`);
  const op = value.op;
  if (typeof op !== "string" || !RULE_OPS.includes(op as RuleOp)) return fail(`${what} needs op: ${RULE_OPS.join(", ")}.`);
  const path = text(value.path, `${what} path`, 200, true);
  const compare = value.value;
  if (compare !== undefined && typeof compare !== "string" && typeof compare !== "number") return fail(`${what} value must be text or a number.`);
  if (op !== "exists" && compare === undefined) return fail(`${what} needs a value to compare with.`);
  return { step: text(value.step, `${what} step`, 8), op: op as RuleOp, ...(path ? { path } : {}), ...(compare !== undefined ? { value: typeof compare === "string" ? text(compare, `${what} value`, 2_000) : compare } : {}) };
}

function check(value: unknown, id: string): Check | undefined {
  if (value === undefined) return undefined;
  if (!isRecord(value)) return fail(`The check of ${id} must be an object.`);
  const words = text(value.words, `The check of ${id}`, 500, true);
  return { ...(words ? { words } : {}), ...(value.rule !== undefined ? { rule: rule(value.rule, `The check rule of ${id}`) } : {}) };
}

const PROGRAM_FILE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/;
function timeout(value: unknown, id: string): number {
  if (typeof value !== "number" || !Number.isInteger(value) || value < LIMITS.minTimeoutSeconds || value > LIMITS.maxTimeoutSeconds) {
    return fail(`The time limit of ${id} is a whole number of seconds from ${LIMITS.minTimeoutSeconds} to ${LIMITS.maxTimeoutSeconds}.`);
  }
  return value;
}

/** Checks one step's shape. Ids and references are checked by `checkWorkflow`. */
export function checkStep(value: unknown): Step {
  if (!isRecord(value)) return fail("A step must be an object.");
  const id = text(value.id, "A step id", 8);
  if (!STEP_ID.test(id)) fail(`The step id "${id}" must look like s1, s2, ...`);
  const base = {
    id,
    label: oneLine(text(value.label, `The label of ${id}`, 300), 160) || fail(`${id} needs a label.`),
    ...(value.when !== undefined ? { when: isRecord(value.when) ? { decide: text(value.when.decide, `The decide of ${id}`, 8), case: text(value.when.case, `The case of ${id}`, 40) } : fail(`The "when" of ${id} must be { decide, case }.`) } : {}),
    ...(value.check !== undefined ? { check: check(value.check, id) } : {}),
    ...(value.judgement === true ? { judgement: true } : {}),
    ...(value.timeoutSeconds !== undefined ? { timeoutSeconds: timeout(value.timeoutSeconds, id) } : {}),
  };
  switch (value.kind) {
    case "shell": {
      const cwd = text(value.cwd, `The folder of ${id}`, 1_000, true);
      return { ...base, kind: "shell", command: text(value.command, `The command of ${id}`, 20_000) || fail(`${id} needs a command.`), ...(cwd ? { cwd } : {}) };
    }
    case "app": {
      if (!isRecord(value.args)) return fail(`The arguments of ${id} must be an object.`);
      const args: Record<string, Value> = {};
      for (const [key, item] of Object.entries(value.args)) args[key] = val(item, `Argument ${key} of ${id}`);
      return { ...base, kind: "app", app: text(value.app, `The app of ${id}`, 60), tool: text(value.tool, `The tool of ${id}`, 120) || fail(`${id} needs a tool.`), args };
    }
    case "browser": return { ...base, kind: "browser", url: val(value.url, `The address of ${id}`, 4_000) };
    case "file": return { ...base, kind: "file", path: val(value.path, `The path of ${id}`, 1_000), content: val(value.content, `The content of ${id}`) };
    case "ai": {
      const input = value.input === undefined ? undefined : ref(value.input, `The input of ${id}`);
      return { ...base, kind: "ai", judgement: true, instruction: text(value.instruction, `The instruction of ${id}`, 8_000) || fail(`${id} needs an instruction.`), ...(input ? { input } : {}) };
    }
    case "decide": {
      if (!Array.isArray(value.cases) || value.cases.length < 1 || value.cases.length > LIMITS.cases) return fail(`${id} needs 1 to ${LIMITS.cases} cases.`);
      const cases = value.cases.map((item, index): DecideCase => {
        if (!isRecord(item)) return fail(`Case ${index + 1} of ${id} must be an object.`);
        const rules = item.rules === undefined ? undefined : Array.isArray(item.rules) && item.rules.length <= LIMITS.rules ? item.rules.map((entry, n) => rule(entry, `Rule ${n + 1} of ${id}`)) : fail(`A case of ${id} has more than ${LIMITS.rules} rules.`);
        return { name: oneLine(text(item.name, `A case of ${id}`, 40), 40) || fail(`A case of ${id} needs a name.`), ...(rules?.length ? { rules } : {}) };
      });
      if (new Set(cases.map((item) => item.name)).size !== cases.length) fail(`Two cases of ${id} share a name.`);
      const otherwise = text(value.otherwise, `The otherwise case of ${id}`, 40, true);
      if (otherwise && !cases.some((item) => item.name === otherwise)) fail(`The otherwise case of ${id} is not one of its cases.`);
      return { ...base, kind: "decide", question: text(value.question, `The question of ${id}`, 500) || fail(`${id} needs a question.`), cases, ...(otherwise ? { otherwise } : {}) };
    }
    case "delegate": {
      if (!Array.isArray(value.tasks) || value.tasks.length < 1 || value.tasks.length > LIMITS.delegateTasks) return fail(`${id} needs 1 to ${LIMITS.delegateTasks} tasks.`);
      const tasks = value.tasks.map((item, index): DelegateTask => {
        if (!isRecord(item)) return fail(`Task ${index + 1} of ${id} must be an object.`);
        const doneWhen = text(item.doneWhen, `The check of task ${index + 1} of ${id}`, 500, true);
        return { bot: text(item.bot, `The teammate of task ${index + 1} of ${id}`, 60), task: text(item.task, `Task ${index + 1} of ${id}`, 8_000), ...(doneWhen ? { doneWhen } : {}) };
      });
      return { ...base, kind: "delegate", judgement: true, tasks };
    }
    case "computer": {
      if (!Array.isArray(value.actions) || value.actions.length < 1 || value.actions.length > LIMITS.computerActions) return fail(`${id} needs 1 to ${LIMITS.computerActions} desktop actions.`);
      const actions = value.actions.map((item, index): ComputerAction => {
        if (!isRecord(item) || !COMPUTER_ACTION_TOOLS.includes(item.tool as ComputerActionTool)) return fail(`Action ${index + 1} of ${id} must be one of ${COMPUTER_ACTION_TOOLS.join(", ")}.`);
        if (!isRecord(item.args)) return fail(`The arguments of action ${index + 1} of ${id} must be an object.`);
        const args: Record<string, Value> = {};
        for (const [key, entry] of Object.entries(item.args)) args[key] = val(entry, `Argument ${key} of action ${index + 1} of ${id}`, 4_000);
        return { tool: item.tool as ComputerActionTool, args };
      });
      return { ...base, kind: "computer", actions };
    }
    case "program": {
      if (!PROGRAM_LANGUAGES.includes(value.language as ProgramLanguage)) return fail(`The language of ${id} is one of ${PROGRAM_LANGUAGES.join(", ")}.`);
      const file = text(value.file, `The file of ${id}`, 80);
      if (!PROGRAM_FILE.test(file)) fail(`The file of ${id} is a plain file name, like report.py.`);
      return { ...base, kind: "program", language: value.language as ProgramLanguage, file, source: text(value.source, `The program of ${id}`, LIMITS.programBytes) || fail(`${id} needs a program.`) };
    }
    default: return fail(`${id} has an unknown kind.`);
  }
}

/** Refs a step reads: inputs and earlier steps. */
export function stepRefs(step: Step): Ref[] {
  const values: unknown[] = [];
  switch (step.kind) {
    case "app": values.push(...Object.values(step.args)); break;
    case "browser": values.push(step.url); break;
    case "file": values.push(step.path, step.content); break;
    case "ai": values.push(step.input); break;
    case "computer": for (const action of step.actions) values.push(...Object.values(action.args)); break;
    default: break;
  }
  return values.filter((item): item is Ref => isRecord(item));
}
/** Ids of earlier steps a step reads: refs, its check rule and its case's rules. */
export function stepNeeds(step: Step): string[] {
  const ids = stepRefs(step).flatMap((item) => "$step" in item ? [item.$step] : []);
  if (step.check?.rule && step.check.rule.step !== step.id) ids.push(step.check.rule.step);
  if (step.kind === "decide") for (const item of step.cases) for (const entry of item.rules ?? []) ids.push(entry.step);
  return [...new Set(ids)];
}

/** Checks a whole workflow: limits, unique ids, refs to inputs and to earlier steps, cases. */
export function checkWorkflow(value: unknown): Workflow {
  try {
    if (!isRecord(value)) return fail("A workflow must be an object.");
    if (value.version !== 1) fail("This workflow was saved by a newer version of the app.");
    const name = text(value.name, "The name", LIMITS.nameLength);
    if (!WORKFLOW_NAME.test(name)) fail("A name uses lowercase letters, digits and hyphens.");
    if (!Array.isArray(value.inputs) || value.inputs.length > 20) fail("A workflow has at most 20 inputs.");
    const inputs = (value.inputs as unknown[]).map((item): WorkflowInput => {
      if (!isRecord(item)) return fail("An input must be an object.");
      const inputName = text(item.name, "An input name", LIMITS.inputName);
      if (!INPUT_NAME.test(inputName)) fail(`The input name "${inputName}" uses lowercase letters, digits and underscores.`);
      const description = text(item.description, `The description of ${inputName}`, 300, true);
      const fallback = text(item.default, `The saved value of ${inputName}`, LIMITS.inputValue, true);
      return { name: inputName, ...(description ? { description } : {}), ...(fallback !== undefined ? { default: fallback } : {}) };
    });
    if (new Set(inputs.map((item) => item.name)).size !== inputs.length) fail("Two inputs share a name.");
    if (!Array.isArray(value.steps) || value.steps.length < 1) fail("A workflow needs at least one step.");
    if ((value.steps as unknown[]).length > LIMITS.steps) fail(`A workflow has at most ${LIMITS.steps} steps.`);
    const steps = (value.steps as unknown[]).map(checkStep);
    const seen = new Map<string, Step>();
    const inputNames = new Set(inputs.map((item) => item.name));
    for (const step of steps) {
      if (seen.has(step.id)) fail(`Two steps use the id ${step.id}.`);
      for (const item of stepRefs(step)) {
        if ("$arg" in item && !inputNames.has(item.$arg)) fail(`${step.id} reads an input "${item.$arg}" the workflow does not have.`);
      }
      for (const id of stepNeeds(step)) if (!seen.has(id)) fail(`${step.id} reads ${id}, which does not come before it.`);
      if (step.when) {
        const decide = seen.get(step.when.decide);
        if (!decide || decide.kind !== "decide") fail(`${step.id} follows ${step.when.decide}, which is not an earlier decide step.`);
        else if (!decide.cases.some((item) => item.name === step.when!.case)) fail(`${step.id} follows a case "${step.when.case}" that ${decide.id} does not have.`);
      }
      seen.set(step.id, step);
    }
    const madeBy = isRecord(value.madeBy) && typeof value.madeBy.botId === "string" && typeof value.madeBy.name === "string" ? { botId: value.madeBy.botId.slice(0, 64), name: value.madeBy.name.slice(0, 60) } : undefined;
    const now = Date.now();
    const workflow: Workflow = {
      version: 1, name,
      summary: oneLine(text(value.summary, "The summary", 2_000), LIMITS.summaryLength) || fail("A workflow needs a summary."),
      inputs, steps, ...(madeBy ? { madeBy } : {}),
      createdAt: typeof value.createdAt === "number" ? value.createdAt : now,
      updatedAt: typeof value.updatedAt === "number" ? value.updatedAt : now,
    };
    if (new TextEncoder().encode(JSON.stringify(workflow)).length > LIMITS.workflowBytes) fail("This workflow is larger than 256 KB.");
    return workflow;
  } catch (error) {
    if (error instanceof FormatError) throw new Error(error.message);
    throw error;
  }
}

/** The next free step id. */
export function nextStepId(steps: readonly Step[]): string {
  const used = new Set(steps.map((step) => step.id));
  for (let n = 1; ; n += 1) if (!used.has(`s${n}`)) return `s${n}`;
}

const host = (value: Value): string => {
  if (typeof value !== "string") return "$arg" in value ? `the ${value.$arg}` : "an earlier result";
  try { return new URL(value).hostname.replace(/^www\./, "") || value; } catch { return oneLine(value, 60); }
};
const base = (value: Value): string => typeof value === "string" ? value.split(/[\\/]/).filter(Boolean).pop() ?? value : "$arg" in value ? `the ${value.$arg}` : "an earlier result";

const READ_VERBS = new Set(["get", "list", "search", "read", "fetch", "find", "query", "lookup", "view", "describe", "count"]);
/** A connector tool that only reads, by its verb: `list_issues`, `github_get_file`. */
export function isReadTool(tool: string): boolean {
  return tool.split("_").slice(0, 2).some((word) => READ_VERBS.has(word));
}

/** The plain line a step shows, for steps that were not labelled by hand. */
export function stepLine(step: Step): string {
  switch (step.kind) {
    case "shell": {
      const fetch = /^\s*(?:curl|wget)\b.*?(https?:\/\/\S+)/.exec(step.command);
      return fetch ? `Fetch ${host(fetch[1]!.replace(/["']$/, ""))}` : `Run ${oneLine(step.command, 60)}`;
    }
    case "app": return isReadTool(step.tool) ? `Read from ${step.app}` : `${step.app}: ${step.tool.replace(/^(github|slack)_/, "").replace(/_/g, " ")}`;
    case "browser": return `Open ${host(step.url)}`;
    case "file": return `Write ${base(step.path)}`;
    case "ai": return oneLine(step.instruction, 80);
    case "decide": return `Decide: ${oneLine(step.question, 70)}`;
    case "program": return `Run program ${step.file}`;
    case "delegate": return `Ask ${step.tasks.map((task) => task.bot).join(", ")}`;
    case "computer": return `On the computer: ${oneLine(step.actions.slice(0, 3).map(actionLine).join(", "), 100)}${step.actions.length > 3 ? `, and ${step.actions.length - 3} more` : ""}`;
  }
}

const ACTION_VERBS: Record<ComputerActionTool, string> = {
  computer_click: "click", computer_move: "point at", computer_drag: "drag", computer_scroll: "scroll", computer_type: "type text",
  computer_key: "press", computer_open_app: "open", computer_open_url: "open", computer_wait: "wait",
};
/**
 * One desktop action in a few words: "click Send", "press cmd+s", "open Mail". Typed text is never
 * named (it may be private); the action says only that it types.
 */
export function actionLine(action: ComputerAction): string {
  const verb = ACTION_VERBS[action.tool];
  const plain = (value: Value | undefined) => typeof value === "string" ? oneLine(value, 40) : value ? ("$arg" in value ? `the ${value.$arg}` : "an earlier result") : "";
  const subject = action.tool === "computer_type" || action.tool === "computer_wait" ? ""
    : action.tool === "computer_key" ? plain(action.args.keys)
    : action.tool === "computer_open_app" ? plain(action.args.name)
    : action.tool === "computer_open_url" ? host(action.args.url ?? "")
    : plain(action.args.target);
  return subject ? `${verb} ${subject}` : verb;
}
