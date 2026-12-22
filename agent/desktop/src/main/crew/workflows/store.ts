/**
 * The saved workflows, their runs and the undo tokens, kept as JSON files in the feature's data
 * folder. Every change goes through one queue, so two writes never interleave.
 */
import { createHash, randomBytes } from "node:crypto";
import { checkWorkflow, stepLine, uniqueName, WORKFLOW_NAME } from "./format.js";
import { scrubValue } from "./scrub.js";
import { LIMITS, type RunRecord, type Workflow, type WorkflowSettings, type WorkflowSummary } from "./types.js";

/** The part of the feature context the store needs. */
export interface JsonFiles {
  readJson<T>(file: string, fallback: T): Promise<T>;
  writeJson(file: string, value: unknown): Promise<void>;
  /** Writes a plain text file beside the JSON (the readable steps file); absent in tests that do not need it. */
  writeText?(file: string, text: string): Promise<void>;
}

interface UndoEntry {
  token: string;
  /** What undoing does, in words: "Removed review-pr.", for example. */
  label: string;
  /** Each name it changed: what was there before, and the sha of what it left (null: nothing). */
  changes: { name: string; before: Workflow | null; after: string | null }[];
  at: number;
}
interface WorkflowFile { version: 1; workflows: Workflow[] }
interface RunsFile { version: 1; runs: Record<string, RunRecord[]> }

const WORKFLOWS = "workflows.json";
const RUNS = "runs.json";
const UNDO = "undo.json";
const SETTINGS = "settings.json";
/** The same workflows as plain numbered steps, rewritten on every change, for reading in any editor. */
export const STEPS_FILE = "workflows.md";

/** `workflows.md`: each workflow, its inputs and its steps, one line a step. Never read back. */
export function stepsDocument(workflows: readonly Workflow[]): string {
  const parts = ["# Saved workflows", "", "Written by the app on every change. Edit workflows in the app; changes here are not read back.", ""];
  for (const workflow of [...workflows].sort((a, b) => a.name.localeCompare(b.name))) {
    parts.push(`## /${workflow.name}`, "", workflow.summary, "");
    if (workflow.inputs.length) parts.push(`Inputs: ${workflow.inputs.map((input) => input.name).join(", ")}`, "");
    workflow.steps.forEach((step, index) => parts.push(`${index + 1}. [${step.kind}] ${stepLine(step)}${step.judgement ? " (judgement)" : ""}`));
    parts.push("");
  }
  return parts.join("\n");
}
const UNDO_HOURS = 24;

export const shaOf = (workflow: Workflow): string => createHash("sha256").update(JSON.stringify(workflow)).digest("hex");
export const token = (prefix: "wu" | "wr"): string => `${prefix}-${randomBytes(9).toString("hex")}`;

export function summarize(workflow: Workflow): WorkflowSummary {
  return {
    name: workflow.name, summary: workflow.summary, steps: workflow.steps.length,
    kinds: [...new Set(workflow.steps.map((step) => step.kind))],
    apps: [...new Set(workflow.steps.flatMap((step) => step.kind === "app" ? [step.app] : []))],
    inputs: workflow.inputs, ...(workflow.madeBy ? { madeBy: workflow.madeBy } : {}), updatedAt: workflow.updatedAt, sha: shaOf(workflow),
  };
}

export class WorkflowStore {
  private queue: Promise<unknown> = Promise.resolve();
  constructor(private readonly files: JsonFiles, private readonly now: () => number = Date.now) {}

  /** Runs `action` after every earlier change has finished. */
  private serial<T>(action: () => Promise<T>): Promise<T> {
    const next = this.queue.then(action, action);
    this.queue = next.catch(() => undefined);
    return next;
  }

  async all(): Promise<Workflow[]> {
    const file = await this.files.readJson<WorkflowFile>(WORKFLOWS, { version: 1, workflows: [] });
    // A damaged entry is left out rather than hiding every other workflow.
    return (Array.isArray(file.workflows) ? file.workflows : []).flatMap((item) => { try { return [checkWorkflow(item)]; } catch { return []; } });
  }
  async get(name: string): Promise<Workflow | null> {
    return (await this.all()).find((item) => item.name === name) ?? null;
  }

  /** Applies changes by name (null removes) and returns the token that undoes them. */
  private async writeList(workflows: Workflow[]): Promise<void> {
    await this.files.writeJson(WORKFLOWS, { version: 1, workflows } satisfies WorkflowFile);
    // The readable copy is a convenience: failing to write it never fails the change.
    await this.files.writeText?.(STEPS_FILE, stepsDocument(workflows)).catch(() => {});
  }

  private async commit(changes: { name: string; next: Workflow | null }[], label: string, list?: Workflow[]): Promise<string> {
    const workflows = list ?? await this.all();
    const undo: UndoEntry = { token: token("wu"), label, changes: [], at: this.now() };
    let next = workflows;
    for (const change of changes) {
      const before = next.find((item) => item.name === change.name) ?? null;
      undo.changes.push({ name: change.name, before, after: change.next ? shaOf(change.next) : null });
      next = change.next
        ? before ? next.map((item) => item.name === change.name ? change.next! : item) : [...next, change.next]
        : next.filter((item) => item.name !== change.name);
    }
    if (next.length > LIMITS.workflows) throw new Error(`You have ${LIMITS.workflows} saved workflows. Remove one first.`);
    await this.writeList(next);
    const cutoff = this.now() - UNDO_HOURS * 3_600_000;
    const tokens = (await this.files.readJson<UndoEntry[]>(UNDO, [])).filter((item) => item.at >= cutoff);
    await this.files.writeJson(UNDO, [...tokens, undo].slice(-LIMITS.undoTokens));
    return undo.token;
  }

  /** Saves a new workflow. A name the user chose must be free; a made-up one is made unique. */
  save(workflow: Workflow, chosenName: boolean): Promise<{ workflow: Workflow; undo: string }> {
    return this.serial(async () => {
      const list = await this.all();
      const taken = new Set(list.map((item) => item.name));
      if (chosenName && taken.has(workflow.name)) throw new Error(`A workflow named ${workflow.name} already exists. Choose another name.`);
      const saved = checkWorkflow({ ...scrubValue(workflow), name: chosenName ? workflow.name : uniqueName(workflow.name, taken) });
      const undo = await this.commit([{ name: saved.name, next: saved }], `Removed ${saved.name}.`, list);
      return { workflow: saved, undo };
    });
  }

  /** Replaces a workflow with a changed copy (an edit by a bot, a kept fix, an added path). */
  replace(name: string, change: (workflow: Workflow) => Workflow, label: string | (() => string)): Promise<{ workflow: Workflow; undo: string }> {
    return this.serial(async () => {
      const list = await this.all();
      const current = list.find((item) => item.name === name);
      if (!current) throw new Error(`There is no saved workflow named ${name}.`);
      const next = checkWorkflow({ ...scrubValue(change(structuredClone(current))), name, createdAt: current.createdAt, updatedAt: this.now() });
      const undo = await this.commit([{ name, next }], typeof label === "string" ? label : label(), list);
      return { workflow: next, undo };
    });
  }

  private guard(list: Workflow[], name: string, sha: string): Workflow {
    const current = list.find((item) => item.name === name);
    if (!current) throw new Error(`There is no saved workflow named ${name}.`);
    if (shaOf(current) !== sha) throw new Error(`${name} changed since. Reload and try again.`);
    return current;
  }

  rename(name: string, next: string, sha: string): Promise<{ workflow: Workflow; undo: string }> {
    return this.serial(async () => {
      if (!WORKFLOW_NAME.test(next)) throw new Error("A name uses lowercase letters, digits and hyphens, up to 64.");
      const list = await this.all();
      const current = this.guard(list, name, sha);
      if (next === name) return { workflow: current, undo: "" };
      if (list.some((item) => item.name === next)) throw new Error(`A workflow named ${next} already exists. Choose another name.`);
      const renamed = { ...current, name: next, updatedAt: this.now() };
      const undo = await this.commit([{ name, next: null }, { name: next, next: renamed }], `Named it ${name} again.`, list);
      return { workflow: renamed, undo };
    });
  }

  remove(name: string, sha: string): Promise<string> {
    return this.serial(async () => {
      const list = await this.all();
      this.guard(list, name, sha);
      return this.commit([{ name, next: null }], `Restored ${name}.`, list);
    });
  }

  /** Reverts the change a token names, when nothing it touched changed since. */
  undo(undoToken: string): Promise<string> {
    return this.serial(async () => {
      const tokens = await this.files.readJson<UndoEntry[]>(UNDO, []);
      const entry = tokens.find((item) => item.token === undoToken);
      if (!entry) throw new Error("This change can no longer be undone.");
      let list = await this.all();
      for (const change of entry.changes) {
        const current = list.find((item) => item.name === change.name);
        if ((current ? shaOf(current) : null) !== change.after) throw new Error("It changed since. Reload and try again.");
      }
      for (const change of [...entry.changes].reverse()) {
        list = list.filter((item) => item.name !== change.name);
        if (change.before) list.push(change.before);
      }
      if (list.length > LIMITS.workflows) throw new Error(`You have ${LIMITS.workflows} saved workflows. Remove one first.`);
      await this.writeList(list);
      await this.files.writeJson(UNDO, tokens.filter((item) => item.token !== undoToken));
      return entry.label;
    });
  }

  async runs(name: string): Promise<RunRecord[]> {
    const file = await this.files.readJson<RunsFile>(RUNS, { version: 1, runs: {} });
    return [...(file.runs[name] ?? [])].sort((a, b) => b.startedAt - a.startedAt);
  }
  async run(runToken: string): Promise<RunRecord | null> {
    const file = await this.files.readJson<RunsFile>(RUNS, { version: 1, runs: {} });
    for (const list of Object.values(file.runs)) {
      const found = list.find((item) => item.token === runToken);
      if (found) return found;
    }
    return null;
  }
  /** Saves a run, keeping the newest 12 of each workflow and the runs of at most 200 workflows. */
  putRun(record: RunRecord): Promise<void> {
    return this.serial(async () => {
      const file = await this.files.readJson<RunsFile>(RUNS, { version: 1, runs: {} });
      const others = (file.runs[record.name] ?? []).filter((item) => item.token !== record.token);
      const runs = { ...file.runs, [record.name]: [record, ...others].sort((a, b) => b.startedAt - a.startedAt).slice(0, LIMITS.runsPerWorkflow) };
      const names = Object.keys(runs).sort((a, b) => (runs[b]![0]?.updatedAt ?? 0) - (runs[a]![0]?.updatedAt ?? 0)).slice(0, LIMITS.workflows);
      await this.files.writeJson(RUNS, { version: 1, runs: Object.fromEntries(names.map((name) => [name, runs[name]!])) } satisfies RunsFile);
    });
  }

  async settings(): Promise<WorkflowSettings> {
    const saved = await this.files.readJson<Partial<WorkflowSettings>>(SETTINGS, {});
    return { offer: saved.offer !== false };
  }
  setSettings(settings: WorkflowSettings): Promise<WorkflowSettings> {
    return this.serial(async () => {
      const next = { offer: settings.offer !== false };
      await this.files.writeJson(SETTINGS, next);
      return next;
    });
  }
}
