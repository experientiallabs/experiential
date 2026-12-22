/**
 * Runs a saved workflow for the bot that called `run_workflow`. GP-21: the steps the host can do
 * exactly (writing a file, running a command) it replays itself, without the model, once the person
 * allowed the run; the rest (judgement, decisions, apps, the browser, teammates) it hands the bot,
 * written out exactly, and the bot resumes with what came back. The first failure stops the run and
 * hands it back. The runner keeps the state: which steps are done, which case a decision took,
 * checks, limits and pauses.
 */
import { stepNeeds } from "./format.js";
import { scrubText } from "./scrub.js";
import type { WorkflowStore } from "./store.js";
import { token } from "./store.js";
import { LIMITS, RUN_TOOL, timeoutOf, type Ref, type Rule, type RunRecord, type RunStep, type Step, type Value, type Workflow } from "./types.js";

/** A step the host replays, with its values filled in: a file to write or a command to run. */
export type ReplayStep =
  | { kind: "file"; path: string; content: string }
  | { kind: "shell"; command: string; cwd?: string; env: Record<string, string>; timeoutSeconds: number };
export interface ReplayResult { ok: boolean; output?: string; error?: string; seconds?: number }

export interface RunnerDeps {
  store: WorkflowStore;
  now(): number;
  /** The run changed: the run card rereads it. */
  changed(run: RunRecord): void;
  /** GP-21: does a file or shell step exactly in the run's chat folder. Without it every step goes to the bot. */
  replay?(step: ReplayStep, call: RunCall): Promise<ReplayResult>;
}
export interface RunCall { conversationId: string; botId: string }
interface StepResult {
  id: string; ok: boolean; output?: string; error?: string; seconds?: number; fix?: { command?: string; instruction?: string };
  /** A computer step: actions done exactly, and the one the exact actions stopped at. */
  actionsDone?: number; missed?: { action: number; why: string };
}

const PROGRAM_RUNNERS = { bash: "bash", python: "python3", node: "node" } as const;
const FINAL = new Set<RunStep["state"]>(["done", "skipped", "not-taken"]);
const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const trimError = (text: string) => text.replace(/\s+/g, " ").trim().slice(0, LIMITS.errorChars);
const quote = (text: string) => `'${text.replace(/'/g, `'\\''`)}'`;

/** The value at a dotted path of an output that is JSON; the whole output without a path. */
export function outputAt(output: string | undefined, path?: string): unknown {
  if (output === undefined) return undefined;
  if (!path) return output;
  let value: unknown;
  try { value = JSON.parse(output); } catch { return undefined; }
  for (const key of path.split(".")) {
    if (Array.isArray(value) && /^\d+$/.test(key)) value = value[Number(key)];
    else if (isRecord(value)) value = value[key];
    else return undefined;
  }
  return value;
}

/** Whether a rule holds on the outputs so far; undefined while the step it reads has no output. */
export function ruleHolds(rule: Rule, outputs: ReadonlyMap<string, string>): boolean | undefined {
  if (!outputs.has(rule.step)) return undefined;
  const value = outputAt(outputs.get(rule.step), rule.path);
  const textValue = typeof value === "string" ? value.trim() : value === undefined ? undefined : JSON.stringify(value);
  const numeric = (input: unknown) => typeof input === "number" ? input : Number(typeof input === "string" ? input.trim() : NaN);
  switch (rule.op) {
    case "exists": return value !== undefined && value !== null && textValue !== "";
    case "eq": return textValue === String(rule.value ?? "").trim();
    case "ne": return textValue !== String(rule.value ?? "").trim();
    case "contains": return (textValue ?? "").toLowerCase().includes(String(rule.value ?? "").toLowerCase());
    case "gt": return numeric(value) > numeric(rule.value);
    case "lt": return numeric(value) < numeric(rule.value);
  }
}
const ruleText = (rule: Rule) => `${rule.step}${rule.path ? `.${rule.path}` : ""} ${rule.op}${rule.value !== undefined ? ` ${JSON.stringify(rule.value)}` : ""}`;

const outputsOf = (run: RunRecord) => new Map(run.steps.flatMap((step) => step.output !== undefined && step.state === "done" ? [[step.id, step.output] as const] : []));

function resolve(value: Value, run: RunRecord): string {
  if (typeof value === "string") return value;
  if ("$arg" in value) return run.args[value.$arg] ?? "";
  const found = outputAt(outputsOf(run).get(value.$step), value.path);
  return found === undefined ? `(the output of ${value.$step})` : typeof found === "string" ? found : JSON.stringify(found);
}

/** GP-21: most rounds a delegate step asks for before its doneWhen is met; then it fails. */
export const DELEGATE_ROUNDS = 3;
/** Whether a reply meets a teammate's doneWhen: "contains X" looks for X; other words are the bot's to judge. */
export function doneWhenMet(doneWhen: string, output: string): boolean {
  const contains = /^\s*contains\s+["']?(.+?)["']?\s*$/i.exec(doneWhen);
  return !contains || output.toLowerCase().includes(contains[1]!.toLowerCase());
}

/** The step with its values filled in when the host can replay it exactly; null when it goes to the bot. */
function replayOf(step: Step, run: RunRecord): ReplayStep | null {
  if (step.judgement) return null;
  switch (step.kind) {
    case "file": return { kind: "file", path: resolve(step.path, run), content: resolve(step.content, run) };
    case "shell": return { kind: "shell", command: step.command, ...(step.cwd ? { cwd: step.cwd } : {}), env: { ...run.args }, timeoutSeconds: timeoutOf(step) ?? 300 };
    default: return null;
  }
}

/** The next step to do (deciding by rules and skipping cases not taken), or null when none is ready. */
function nextStep(run: RunRecord, workflow: Workflow): Step | null {
  for (const step of workflow.steps) {
    const state = run.steps.find((item) => item.id === step.id);
    if (!state || FINAL.has(state.state)) continue;
    if (step.when) {
      const chosen = run.chosen[step.when.decide];
      if (chosen === undefined) return null;
      if (chosen !== step.when.case) { state.state = "not-taken"; continue; }
    }
    if (step.kind === "decide") {
      const chosen = decideByRules(step, run);
      if (chosen !== null) { take(run, workflow, step, chosen); continue; }
    }
    return step;
  }
  return null;
}

/** One step, written out for the bot to do exactly. */
function handOff(step: Step, run: RunRecord, index: number): string {
  const head = `${index}. [${step.id}] ${step.label}`;
  const limit = timeoutOf(step);
  const within = limit ? ` Give up after ${limit} s and report it failed.` : "";
  const check = step.check ? `\n   Done when: ${[step.check.words, step.check.rule ? ruleText(step.check.rule) : ""].filter(Boolean).join("; ")}` : "";
  switch (step.kind) {
    case "shell": {
      const env = Object.entries(run.args).filter(([name]) => new RegExp(`\\$\\{?${name}\\b`).test(step.command)).map(([name, value]) => `export ${name}=${quote(value)}; `).join("");
      const command = `${step.cwd ? `cd ${quote(step.cwd)} && ` : ""}${env}${step.command}`;
      return `${head}\n   Run with bash, exactly.${within}\n   ${command.replace(/\n/g, "\n   ")}${check}`;
    }
    case "app": {
      const args = Object.fromEntries(Object.entries(step.args).map(([key, item]) => [key, resolve(item, run)]));
      return `${head}\n   Call the tool ${step.tool} with exactly these arguments: ${JSON.stringify(args)}.${within}${check}`;
    }
    case "browser": return `${head}\n   Open ${resolve(step.url, run)} (web_fetch, or the browser when the user shared one).${within}${check}`;
    case "file": return `${head}\n   Write this to ${resolve(step.path, run)} with the write tool, exactly.${within}\n${resolve(step.content, run)}${check}`;
    case "program": {
      const path = `.workflows/${run.name}/${step.file}`;
      const env = Object.entries(run.args).map(([name, value]) => `export ${name}=${quote(value)}; `).join("");
      return `${head}\n   Write this program to ${path} with the write tool, exactly, then run it with bash: ${env}${PROGRAM_RUNNERS[step.language]} ${quote(path)}${within}\n${step.source}${check}`;
    }
    case "ai": {
      const input = step.input ? `\n   Input:\n${resolve(step.input as Ref, run).slice(0, 8_000)}` : "";
      return `${head}\n   Use your own judgement: ${step.instruction}${input}${check}`;
    }
    case "delegate": return `${head}\n   Hand these to teammates with the subagent tool and wait for every reply:\n${step.tasks.map((task) => `   - ${task.bot}: ${task.task}${task.doneWhen ? ` (done when ${task.doneWhen})` : ""}`).join("\n")}${check}`;
    case "computer": {
      const actions = step.actions.map((action, n) => `   ${n + 1}. ${action.tool} ${JSON.stringify(Object.fromEntries(Object.entries(action.args).map(([key, item]) => [key, resolve(item, run)])))}`);
      return `${head}\n   Do these ${step.actions.length} actions on the computer in order, each with its tool and exactly these arguments. Before each one, find its target (the app, the window, the control) on the screen; when it is not there, or more than one could be meant, stop the exact actions there and finish the rest with your own judgement.${within}\n${actions.join("\n")}${check}`;
    }
    case "decide": return `${head}\n   Decide: ${step.question}\n   Choose exactly one case: ${step.cases.map((item) => JSON.stringify(item.name)).join(", ")}.`;
  }
}

/** Which case a decide step takes from its rules, or null when the bot has to choose. */
function decideByRules(step: Extract<Step, { kind: "decide" }>, run: RunRecord): string | null {
  const outputs = outputsOf(run);
  let unknown = false;
  for (const item of step.cases) {
    if (!item.rules?.length) { unknown = true; continue; }
    const results = item.rules.map((rule) => ruleHolds(rule, outputs));
    if (results.every((result) => result === true)) return item.name;
    if (results.some((result) => result === undefined)) unknown = true;
  }
  return !unknown && step.otherwise ? step.otherwise : null;
}

function take(run: RunRecord, workflow: Workflow, decide: Extract<Step, { kind: "decide" }>, chosen: string): void {
  run.chosen[decide.id] = chosen;
  const state = run.steps.find((item) => item.id === decide.id)!;
  Object.assign(state, { state: "done", output: chosen });
  if (!workflow.steps.some((step) => step.when?.decide === decide.id && step.when.case === chosen)) run.unsavedCase = { decide: decide.id, case: chosen };
}

/**
 * Hands out the next steps, up to a decision the bot must make, a step that needs an output not
 * reported yet, or (with `replaying`) a step the host does itself.
 */
function advance(run: RunRecord, workflow: Workflow, now: number, replaying = false): string {
  const batch: Step[] = [];
  for (const step of workflow.steps) {
    const state = run.steps.find((item) => item.id === step.id);
    if (!state || FINAL.has(state.state)) continue;
    if (step.when) {
      const chosen = run.chosen[step.when.decide];
      if (chosen === undefined) break;
      if (chosen !== step.when.case) { state.state = "not-taken"; continue; }
    }
    if (stepNeeds(step).some((id) => batch.some((item) => item.id === id))) break;
    if (replaying && batch.length && replayOf(step, run)) break;
    if (step.kind === "decide") {
      if (batch.length) break;
      const chosen = decideByRules(step, run);
      if (chosen !== null) { take(run, workflow, step, chosen); continue; }
      Object.assign(state, { state: "handed", handedAt: now });
      batch.push(step);
      break;
    }
    Object.assign(state, { state: "handed", handedAt: now });
    batch.push(step);
  }
  const header = `Run ${run.token} of "${run.name}"`;
  if (!batch.length) {
    run.status = "finished";
    const done = run.steps.filter((item) => item.state === "done").length;
    return `${header} finished: ${done} of ${run.steps.length} steps done${run.unsavedCase ? `; the "${run.unsavedCase.case}" case has no saved steps, so do what it needs with your own judgement` : ""}. Tell the user the result in a few lines.`;
  }
  const deciding = batch[0]!.kind === "decide";
  const inputs = Object.entries(run.args).map(([name, value]) => `${name}=${JSON.stringify(value)}`).join(", ");
  const reply = deciding
    ? `{"case":"<one case>"}`
    : `{"steps":[${batch.map((step) => `{"id":"${step.id}","ok":true,"seconds":<how long it took>,"output":"<what came back, short>"${step.kind === "computer" ? `,"actions_done":<how many actions you did exactly>,"missed":{"action":<the number it stopped at>,"why":"<what was not on the screen>"} (only when one missed)` : ""}}`).join(",")}]}`;
  return [
    `${header}${inputs ? ` with ${inputs}` : ""}. ${deciding ? "Make this decision" : "Do these steps in order with your own tools, exactly as written"}:`,
    batch.map((step, index) => handOff(step, run, index + 1)).join("\n\n"),
    `Then call ${RUN_TOOL} with resume "${run.token}" and response ${reply}.`,
    deciding ? "" : `If a step fails, stop there and report it with "ok":false and "error". Never retry a step that changes something; if you fix the cause and it then works, add "fix" with the corrected "command" (shell) or what you did differently ("instruction").`,
  ].filter(Boolean).join("\n\n");
}

function parseResponse(text: string, handed: Step[]): { results: StepResult[]; chosen?: string } {
  const trimmed = text.trim();
  let parsed: unknown;
  if (trimmed.startsWith("{")) { try { parsed = JSON.parse(trimmed); } catch { parsed = undefined; } }
  if (isRecord(parsed)) {
    const results = (Array.isArray(parsed.steps) ? parsed.steps : []).flatMap((item): StepResult[] => isRecord(item) && typeof item.id === "string" ? [{
      id: item.id, ok: item.ok !== false,
      ...(item.output !== undefined ? { output: typeof item.output === "string" ? item.output : JSON.stringify(item.output) } : {}),
      ...(typeof item.error === "string" ? { error: item.error } : {}),
      ...(typeof item.seconds === "number" && Number.isFinite(item.seconds) ? { seconds: item.seconds } : {}),
      ...(typeof item.actions_done === "number" && Number.isInteger(item.actions_done) && item.actions_done >= 0 ? { actionsDone: item.actions_done } : {}),
      ...(isRecord(item.missed) && typeof item.missed.action === "number" && Number.isInteger(item.missed.action) && item.missed.action >= 1
        ? { missed: { action: item.missed.action, why: trimError(typeof item.missed.why === "string" ? item.missed.why : "") || "the target was not on the screen" } } : {}),
      ...(isRecord(item.fix) ? { fix: { ...(typeof item.fix.command === "string" ? { command: item.fix.command } : {}), ...(typeof item.fix.instruction === "string" ? { instruction: item.fix.instruction } : {}) } } : {}),
    }] : []);
    return { results, ...(typeof parsed.case === "string" ? { chosen: parsed.case.trim() } : {}) };
  }
  // Plain text: a decision's case, or what came back from the last step (earlier ones done).
  if (handed[0]?.kind === "decide") return { results: [], chosen: trimmed };
  return { results: handed.map((step, index) => ({ id: step.id, ok: true, ...(index === handed.length - 1 ? { output: trimmed } : {}) })) };
}

/** How far a computer step's exact actions got: all of them when the bot reports nothing more. */
export function computerProgress(total: number, result: Pick<StepResult, "ok" | "actionsDone" | "missed">): NonNullable<RunStep["progress"]> {
  const missedAt = result.missed ? Math.min(result.missed.action, total) : undefined;
  const done = Math.min(total, Math.max(0, result.actionsDone ?? (missedAt !== undefined ? missedAt - 1 : result.ok ? total : 0)));
  return { done, total, ...(result.missed && missedAt !== undefined ? { stoppedAt: { action: missedAt, why: result.missed.why } } : {}) };
}

function record(run: RunRecord, state: RunStep, output: string | undefined): void {
  if (output === undefined) return;
  const used = run.steps.reduce((sum, item) => sum + (item.output?.length ?? 0), 0);
  state.output = used >= LIMITS.outputBytes ? "[not kept: this run's output limit was reached]" : scrubText(output.slice(0, Math.min(LIMITS.stepOutput, LIMITS.outputBytes - used)));
}

export class WorkflowRunner {
  constructor(private readonly deps: RunnerDeps) {}

  private async save(run: RunRecord): Promise<void> {
    run.updatedAt = this.deps.now();
    await this.deps.store.putRun(run);
    this.deps.changed(run);
  }

  /** Starts a run: checks the inputs, then hands out the first steps. */
  async start(name: string, given: unknown, call: RunCall): Promise<string> {
    const workflow = await this.deps.store.get(name);
    if (!workflow) {
      const names = (await this.deps.store.all()).map((item) => item.name).slice(0, 20);
      throw new Error(`There is no saved workflow named ${name}.${names.length ? ` Saved: ${names.join(", ")}.` : ""}`);
    }
    if (given !== undefined && !isRecord(given)) throw new Error("args must be an object of input names to values.");
    const args: Record<string, string> = {};
    const savedInputs: string[] = [];
    const known = new Set(workflow.inputs.map((input) => input.name));
    const unknown = Object.keys(given ?? {}).filter((key) => !known.has(key));
    if (unknown.length) throw new Error(`${name} has no input ${unknown.join(", ")}. Its inputs: ${[...known].join(", ") || "none"}.`);
    const missing: string[] = [];
    for (const input of workflow.inputs) {
      const value = (given as Record<string, unknown> | undefined)?.[input.name];
      if (value !== undefined && value !== null && String(value) !== "") args[input.name] = String(value).slice(0, LIMITS.inputValue);
      else if (input.default !== undefined) { args[input.name] = input.default; savedInputs.push(input.name); }
      else missing.push(`${input.name}${input.description ? ` (${input.description})` : ""}`);
    }
    if (missing.length) throw new Error(`Ask the user for: ${missing.join(", ")}. Then run ${name} again.`);
    const now = this.deps.now();
    const run: RunRecord = {
      token: token("wr"), name, summary: workflow.summary, conversationId: call.conversationId, botId: call.botId,
      status: "running", startedAt: now, updatedAt: now, activeMs: 0, args, savedInputs,
      steps: workflow.steps.map((step) => ({ id: step.id, state: "waiting" })), chosen: {},
    };
    const text = await this.drive(run, workflow, now);
    await this.save(run);
    return text;
  }

  /** Records what came back for the handed steps, then hands out the next ones. */
  async resume(runToken: string, response: unknown): Promise<string> {
    const run = await this.deps.store.run(runToken);
    if (!run) throw new Error("This run is gone. Start the workflow again.");
    if (run.status === "finished") throw new Error("This run already finished.");
    if (run.status === "expired") throw new Error("This run expired. Start the workflow again.");
    const now = this.deps.now();
    if (now - run.updatedAt > LIMITS.pausedHours * 3_600_000) return this.expire(run, `waited more than ${LIMITS.pausedHours} hours`);
    if (run.status === "running") run.activeMs += now - run.updatedAt;
    if (run.activeMs > LIMITS.runMinutes * 60_000) return this.expire(run, `passed its ${LIMITS.runMinutes}-minute limit`);
    const workflow = await this.deps.store.get(run.name);
    if (!workflow) throw new Error(`The workflow ${run.name} was removed.`);
    if (typeof response !== "string" || !response.trim()) throw new Error("Give the response: what came back from the steps.");
    if (response.length > LIMITS.response) throw new Error(`The response is longer than ${LIMITS.response} characters. Keep outputs short.`);
    const handed = workflow.steps.filter((step) => ["handed", "failed"].includes(run.steps.find((item) => item.id === step.id)?.state ?? ""));
    const { results, chosen } = parseResponse(response, handed);
    run.status = "running";
    delete run.stoppedAt;
    // Steps of one hand-off run one after another, so each may take its own limit plus those before it.
    let budget = 0;
    for (const step of handed) {
      const state = run.steps.find((item) => item.id === step.id)!;
      const limit = timeoutOf(step);
      budget = limit === undefined ? Infinity : budget + limit;
      if (step.kind === "decide") {
        if (!chosen) return `${this.header(run)}: choose one case of ${step.id} and call ${RUN_TOOL} again with response {"case":"<one case>"}.`;
        take(run, workflow, step, step.cases.find((item) => item.name.toLowerCase() === chosen.toLowerCase())?.name ?? chosen.slice(0, 40));
        continue;
      }
      const result = results.find((item) => item.id === step.id);
      if (!result) break;
      const stopped = await this.settle(run, step, state, result, now, limit, budget);
      if (stopped) return stopped;
    }
    const text = await this.drive(run, workflow, now);
    await this.save(run);
    return text;
  }

  /**
   * Records one step's result: its output, a computer step's progress, its time limit and its check.
   * A failure stops the run and returns what to tell the bot; null when the step is done.
   */
  private async settle(run: RunRecord, step: Step, state: RunStep, result: StepResult, now: number, limit: number | undefined, budget: number): Promise<string | null> {
    const wasFailed = state.state === "failed";
    // GP-21: a delegate step whose replies miss a doneWhen is asked again, up to three rounds.
    if (step.kind === "delegate" && result.ok) {
      const missed = step.tasks.filter((task) => task.doneWhen && !doneWhenMet(task.doneWhen, result.output ?? ""));
      state.rounds = (state.rounds ?? 0) + 1;
      if (missed.length && state.rounds < DELEGATE_ROUNDS) {
        record(run, state, result.output);
        Object.assign(state, { state: "handed", handedAt: now });
        await this.save(run);
        return `${this.header(run)}: round ${state.rounds} of ${step.id} (${step.label}) is not done yet: ${missed.map((task) => `${task.bot} (done when ${task.doneWhen})`).join(", ")}. Send ${missed.length === 1 ? "that teammate" : "those teammates"} the task again with what is still missing, then call ${RUN_TOOL} with resume "${run.token}" and the result of ${step.id}.`;
      }
      if (missed.length) result = { ...result, ok: false, error: `Not done after ${state.rounds} rounds: ${missed.map((task) => task.bot).join(", ")}` };
    }
    record(run, state, result.output);
    if (step.kind === "computer") state.progress = computerProgress(step.actions.length, result);
    let failure = result.ok ? undefined : trimError(result.error ?? result.output ?? "The step failed.");
    const late = limit !== undefined && ((result.seconds ?? 0) > limit
      || (!wasFailed && state.handedAt !== undefined && Number.isFinite(budget) && now - state.handedAt > budget * 1_000));
    if (!failure && late) failure = `Took longer than ${limit} s`;
    const rule = step.check?.rule;
    if (!failure && rule) {
      const holds = ruleHolds({ ...rule, step: rule.step || step.id }, new Map([...outputsOf(run), [step.id, state.output ?? ""]]));
      state.check = { passed: holds === true, text: ruleText(rule) };
      if (holds !== true) failure = `Check failed: ${ruleText(rule)}`;
    } else if (step.check?.words) state.check = { passed: !failure, text: step.check.words };
    if (failure) {
      Object.assign(state, { state: "failed", error: failure });
      run.status = "stopped";
      run.stoppedAt = step.id;
      for (const later of run.steps) if (later.state === "handed") later.state = "waiting";
      await this.save(run);
      return `${this.header(run)} stopped at ${step.id} (${step.label}): ${failure}\nTell the user what failed. To go on after fixing the cause, call ${RUN_TOOL} with resume "${run.token}" and the result of ${step.id}.`;
    }
    state.state = "done";
    delete state.error;
    if (wasFailed) run.recovered = { step: step.id, ...(result.fix && (result.fix.command || result.fix.instruction) ? { fix: result.fix } : {}) };
    return null;
  }

  /** GP-21: replays the steps the host can do exactly, one by one, then hands the bot what is left. */
  private async drive(run: RunRecord, workflow: Workflow, now: number): Promise<string> {
    const replay = this.deps.replay;
    if (!replay) return advance(run, workflow, now);
    for (;;) {
      const step = nextStep(run, workflow);
      const exact = step ? replayOf(step, run) : null;
      if (!step || !exact) return advance(run, workflow, now, true);
      const state = run.steps.find((item) => item.id === step.id)!;
      Object.assign(state, { state: "handed", handedAt: this.deps.now() });
      this.deps.changed(run);
      const outcome = await replay(exact, { conversationId: run.conversationId, botId: run.botId }).catch((error: Error) => ({ ok: false, error: error.message }) as ReplayResult);
      state.replayed = true;
      const stopped = await this.settle(run, step, state, { id: step.id, ...outcome }, this.deps.now(), timeoutOf(step), timeoutOf(step) ?? Infinity);
      if (stopped) return stopped;
    }
  }

  private header(run: RunRecord): string { return `Run ${run.token} of "${run.name}"`; }
  private async expire(run: RunRecord, why: string): Promise<string> {
    run.status = "expired";
    await this.save(run);
    return `${this.header(run)} ${why} and was closed. Start ${run.name} again if the user still wants it.`;
  }
}
