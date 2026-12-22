/**
 * Saved workflows: a finished run of a bot, kept as steps any bot can run again. Pure types and
 * limits shared by the host module (main) and the renderer cards and page. No Node imports.
 */

/** The feature id: IPC channels `desktop:crew-workflows:<handler>`, data in `<app data>/crew/workflows/`. */
export const WORKFLOWS_FEATURE = "workflows";

export const LIMITS = {
  workflows: 200,
  steps: 40,
  runsPerWorkflow: 12,
  nameLength: 64,
  summaryLength: 160,
  inputName: 40,
  inputValue: 2_000,
  cases: 8,
  rules: 16,
  delegateTasks: 8,
  /** Desktop actions in one computer step. */
  computerActions: 24,
  editSteps: 20,
  response: 20_000,
  /** Bytes of one saved workflow, as JSON. */
  workflowBytes: 256 * 1024,
  /** Bytes of step output a run keeps. */
  outputBytes: 512 * 1024,
  /** Characters of one step's output a run keeps. */
  stepOutput: 8_000,
  errorChars: 400,
  /** A step's own time limit, in seconds: 5 to 3600; defaults by kind in `DEFAULT_TIMEOUTS`. */
  minTimeoutSeconds: 5,
  maxTimeoutSeconds: 3_600,
  programBytes: 64 * 1024,
  /** A run may work for this long, not counting the time it waits stopped at a failed step. */
  runMinutes: 15,
  /** A stopped or waiting run can be resumed for this long. */
  pausedHours: 24,
  promptWorkflows: 20,
  promptBytes: 2_000,
  undoTokens: 100,
} as const;

/** A value read at run time: an input of the run, or (part of) an earlier step's output. */
export type Ref = { $arg: string } | { $step: string; path?: string };
/** A literal, or a ref. Refs are JSON, never templates inside text. */
export type Value = string | Ref;

export type RuleOp = "exists" | "eq" | "ne" | "gt" | "lt" | "contains";
/** A test on an earlier step's output (`path` is a dotted path into its JSON, when it is JSON). */
export interface Rule { step: string; path?: string; op: RuleOp; value?: string | number }
/** "Done when": words the bot checks, and an optional rule the runner checks. */
export interface Check { words?: string; rule?: Rule }

/** One case of a decide step; it is taken when every rule holds (no rules: the bot chooses). */
export interface DecideCase { name: string; rules?: Rule[] }
/** The desktop actions a computer step may repeat: clicks, typing, keys, scrolling, dragging, opening apps and pages. */
export const COMPUTER_ACTION_TOOLS = ["computer_click", "computer_move", "computer_drag", "computer_scroll", "computer_type", "computer_key", "computer_open_app", "computer_open_url", "computer_wait"] as const;
export type ComputerActionTool = typeof COMPUTER_ACTION_TOOLS[number];
/** One desktop action: the computer tool and its arguments (a `target` names the app, window or control it acts on). */
export interface ComputerAction { tool: ComputerActionTool; args: Record<string, Value> }

export interface DelegateTask { bot: string; task: string; doneWhen?: string }

interface StepBase {
  /** `s1`, `s2`, ... unique in the workflow. */
  id: string;
  /** One plain line: "Run npm test", "Write notes.md". */
  label: string;
  /** Only runs when the decide step `decide` took `case`. */
  when?: { decide: string; case: string };
  check?: Check;
  /** The bot redoes this with its own judgement rather than exactly. */
  judgement?: boolean;
  /** Seconds the step may take before the run counts it as failed (steps done by judgement have none). */
  timeoutSeconds?: number;
}
export type Step = StepBase & (
  /** Inputs reach the command as environment variables of the same name. */
  | { kind: "shell"; command: string; cwd?: string }
  | { kind: "app"; app: string; tool: string; args: Record<string, Value> }
  | { kind: "browser"; url: Value }
  | { kind: "file"; path: Value; content: Value }
  | { kind: "ai"; instruction: string; input?: Ref }
  | { kind: "decide"; question: string; cases: DecideCase[]; otherwise?: string }
  | { kind: "delegate"; tasks: DelegateTask[] }
  /** Up to 24 desktop actions done in order; each target is found on the screen first, and a miss hands the rest to the bot. */
  | { kind: "computer"; actions: ComputerAction[] }
  /** A program saved with the workflow: the bot writes `source` to `file` in its folder and runs it. */
  | { kind: "program"; language: ProgramLanguage; file: string; source: string }
);
export const PROGRAM_LANGUAGES = ["bash", "python", "node"] as const;
export type ProgramLanguage = typeof PROGRAM_LANGUAGES[number];
export type StepKind = Step["kind"];

/** Time limits by kind, in seconds; judgement steps (ai, decide, delegate) have none. */
export const DEFAULT_TIMEOUTS: Partial<Record<StepKind, number>> = { shell: 300, program: 600, app: 120, browser: 120, file: 60, computer: 300 };
/** A step's time limit: its own, else its kind's default; undefined for judgement steps. */
export function timeoutOf(step: Pick<Step, "kind" | "timeoutSeconds" | "judgement">): number | undefined {
  if (step.judgement) return undefined;
  return step.timeoutSeconds ?? DEFAULT_TIMEOUTS[step.kind];
}

export interface WorkflowInput { name: string; description?: string; default?: string }

/** One saved workflow (`workflows.json` holds up to 200). */
export interface Workflow {
  version: 1;
  /** Lowercase letters, digits and hyphens; what `/<name>` runs. */
  name: string;
  summary: string;
  inputs: WorkflowInput[];
  steps: Step[];
  /** The bot whose run this was. */
  madeBy?: { botId: string; name: string };
  createdAt: number;
  updatedAt: number;
}

/** What lists show. `sha` guards rename and remove against a copy changed since. */
export interface WorkflowSummary {
  name: string;
  summary: string;
  steps: number;
  kinds: StepKind[];
  apps: string[];
  inputs: WorkflowInput[];
  madeBy?: { botId: string; name: string };
  updatedAt: number;
  sha: string;
}

/** A step of a finished run, as the save offer shows it. */
export interface DraftStep {
  step: Step;
  /** A pure read (it does not change anything). */
  read: boolean;
  /** Ids of earlier steps whose output this one uses. */
  needs: string[];
  /** How many calls it took; failed tries are left out of the draft. */
  tries: number;
  /** What came back this time (trimmed). */
  output?: string;
  failed?: boolean;
  /** Teammates of a delegate step: name and role. */
  who?: { name: string; role: string }[];
}

/** A finished run as it would be saved. */
export interface WorkflowDraft {
  ask: string;
  summary: string;
  name: string;
  inputs: WorkflowInput[];
  steps: DraftStep[];
  /** The run's final reply. */
  outcome: string;
  /** Steps that change something. Worth saving at two. */
  actions: number;
  worth: boolean;
  madeBy?: { botId: string; name: string };
}

/** The user's choices on the save offer. */
export interface SaveChoices {
  draft: WorkflowDraft;
  summary?: string;
  name?: string;
  /** Step ids left out. */
  skip?: string[];
  inputs?: WorkflowInput[];
  /** Time limits changed in the review, by step id. */
  timeouts?: Record<string, number>;
}

export type RunStepState = "waiting" | "handed" | "done" | "failed" | "skipped" | "not-taken";
export interface RunStep {
  id: string;
  state: RunStepState;
  error?: string;
  output?: string;
  check?: { passed: boolean; text: string };
  /** When the step was last handed to the bot. */
  handedAt?: number;
  /** A computer step: how many of its actions were done exactly, and where the exact actions stopped (the bot did the rest). */
  progress?: { done: number; total: number; stoppedAt?: { action: number; why: string } };
  /** GP-21: the app did this step itself, exactly as saved, without the model. */
  replayed?: boolean;
  /** GP-21: a delegate step: how many rounds it took for every teammate's reply to meet its doneWhen. */
  rounds?: number;
}
export type RunStatus = "running" | "stopped" | "finished" | "expired";

/** One run of a saved workflow (`runs.json`, 12 per workflow). */
export interface RunRecord {
  token: string;
  name: string;
  summary: string;
  conversationId: string;
  botId: string;
  status: RunStatus;
  startedAt: number;
  updatedAt: number;
  /** Working time so far, not counting time stopped at a failed step. */
  activeMs: number;
  args: Record<string, string>;
  /** Inputs that kept their saved value. */
  savedInputs: string[];
  steps: RunStep[];
  /** Decide step id -> the case taken. */
  chosen: Record<string, string>;
  /** A case the run took that has no saved steps (the card offers "Add path"). */
  unsavedCase?: { decide: string; case: string };
  /** The step the run stopped at, by id. */
  stoppedAt?: string;
  /** A step that failed, then passed after the bot fixed it; `fix` is what changed. */
  recovered?: { step: string; fix?: { command?: string; instruction?: string } };
}

export interface WorkflowSettings { offer: boolean }

/** The renderer-facing API (`crewFeature<WorkflowsApi>("workflows")`). */
export interface WorkflowsApi {
  settings(): Promise<WorkflowSettings>;
  setSettings(settings: WorkflowSettings): Promise<WorkflowSettings>;
  list(): Promise<WorkflowSummary[]>;
  read(name: string): Promise<{ workflow: Workflow; sha: string } | null>;
  /** A finished turn as it would be saved. `events` are the turn's run events. */
  draft(conversationId: string, events: unknown[]): Promise<WorkflowDraft>;
  summary(ask: string, lines: string[]): Promise<string>;
  /** GP-21: after a save, one line from the helper model through the gateway replaces the local summary; null when it cannot. */
  polishSummary(name: string): Promise<string | null>;
  save(choices: SaveChoices): Promise<{ name: string; sha: string; undo: string }>;
  rename(name: string, next: string, sha: string): Promise<{ name: string; sha: string; undo: string }>;
  remove(name: string, sha: string): Promise<{ undo: string }>;
  /** Reverts the change an undo token names. Returns what was undone, in words. */
  undo(token: string): Promise<string>;
  runs(name: string): Promise<RunRecord[]>;
  run(token: string): Promise<RunRecord | null>;
  /** Adds steps (the bot's own, from the turn) as the path of a case nobody saved steps for. */
  addPath(name: string, decide: string, caseName: string, steps: unknown[]): Promise<{ undo: string }>;
  /** Replaces the step a run recovered from with the fix the bot reported. */
  keepFix(token: string): Promise<{ undo: string }>;
}

/** Tool names. */
export const RUN_TOOL = "run_workflow";
export const EDIT_TOOL = "workflow_edit";
/** The run token a `run_workflow` result starts with: `Run <token> of "<name>"`. */
export const RUN_HEADER = /^Run (wr-[a-z0-9]{6,32}) of "([a-z0-9-]{1,64})"/;
