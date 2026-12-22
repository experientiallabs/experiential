/**
 * `subagent`: delegate tasks to subagents that run in parallel, each in its own empty context and
 * on a model the task may name. Adapted from the upstream agent's subagent example (MIT licensed);
 * see run.ts for how one subagent runs.
 *
 * Every task's model is resolved before any subagent starts, so a misspelled or ambiguous model
 * fails the call with the close matches and costs nothing. Each result reports its model, model
 * calls, tokens and the gateway's settled cost.
 */

import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { defineTool } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { GATEWAY_PROVIDER_ID } from "../gateway/config.js";
import { fetchGatewayModels, type ListedModel } from "../gateway/models.js";
import { type AgentDefinition, describeAgents, discoverAgents, type HostAgent, hostAgentDefinitions } from "./agents.js";
import { chooseModelName, type ModelSource, resolutionProblem, resolveModelName, SUBAGENT_MODEL_ENV } from "./models.js";
import { answeredTask, questionLines } from "./ask-lead.js";
import { emptyUsage, runSubagent, SUBAGENT_EXCLUDED_TOOLS, type SubagentHost, type SubagentProgress, type SubagentSpec } from "./run.js";
import { readSubagentModelSetting } from "./settings.js";
import { repeatedTasks, withoutRepeats } from "./repeats.js";

/** The most tasks one call may run. */
export const MAX_SUBAGENT_TASKS = 8;
/** Model calls one subagent may make, unless the host sets another limit. */
export const DEFAULT_SUBAGENT_MAX_TURNS = 40;
/** The longest answer of one subagent passed back to the parent model. */
const MAX_OUTPUT_CHARS = 12_000;

export interface SubagentToolOptions {
  /** What every subagent shares; `cwd` defaults to the session's, `maxTurns` to DEFAULT_SUBAGENT_MAX_TURNS. */
  host: Omit<SubagentHost, "cwd" | "maxTurns"> & { cwd?: string; maxTurns?: number };
  /** Where the gateway listing is cached (shared with the provider's). */
  cacheDir?: string;
  /** The settings directory the saved default (`/subagent-model`) is read from; none in the runner. */
  settingsDir?: string;
  /** The user's agent definitions (`~/.exp-code/agents`); none in the runner. */
  userAgentsDir?: string;
  /** Read project agent definitions (`.exp-code/agents`); off in the runner, whose working directory the model writes. */
  projectAgents?: boolean;
  /** Definitions the host supplies directly (a desktop app's teammates); they win over files of the same name. */
  hostAgents?: readonly HostAgent[];
  env?: NodeJS.ProcessEnv;
  /** The gateway's models; defaults to its listing. Injectable for tests. */
  listModels?: () => Promise<ListedModel[]>;
}

const taskSchema = Type.Object({
  task: Type.String({ description: "The complete, self-contained instructions for this subagent. It sees nothing of this conversation, so include every file path, fact and goal it needs." }),
  model: Type.Optional(
    Type.String({
      description:
        'The model this subagent runs on, exactly as the user named it: a gateway slug ("gemini-4-neon"), a display name ("Gemini 4 Neon") or a short name ("neon"). Omit it to use the default subagent model.'
    })
  ),
  agent: Type.Optional(Type.String({ description: "The name of an agent definition to run as (its instructions, tools and default model)." })),
  name: Type.Optional(Type.String({ description: "A short label for this subagent in the progress display." })),
  answer: Type.Optional(
    Type.String({
      description:
        'Your answer to the question this agent asked you in its last result ("Question for you"). Restate its task in "task"; it starts fresh and gets its question and your answer with the task.'
    })
  )
});

const subagentSchema = Type.Object({
  tasks: Type.Array(taskSchema, { minItems: 1, maxItems: MAX_SUBAGENT_TASKS, description: `One entry per subagent (1 to ${MAX_SUBAGENT_TASKS}); they all run at the same time.` })
});

type TaskInput = { task: string; model?: string; agent?: string; name?: string; answer?: string };

/** One subagent's entry in the tool's details. */
export interface SubagentResult extends SubagentProgress {
  label: string;
  model: string;
  modelSource: ModelSource;
  agent?: string;
  task: string;
}

export interface SubagentDetails {
  results: SubagentResult[];
  totalCostUsd: number;
}

function formatUsd(value: number): string {
  return `$${value > 0 && value < 1 ? value.toFixed(4) : value.toFixed(2)}`;
}

/** "3 model calls, 1,200 in / 300 out tokens, $0.0021". */
export function formatUsage(usage: SubagentProgress["usage"]): string {
  const calls = `${usage.turns} model call${usage.turns === 1 ? "" : "s"}`;
  return `${calls}, ${(usage.input + usage.cacheRead).toLocaleString("en-US")} in / ${usage.output.toLocaleString("en-US")} out tokens, ${formatUsd(usage.costUsd)}`;
}

function clip(text: string): string {
  return text.length <= MAX_OUTPUT_CHARS ? text : `${text.slice(0, MAX_OUTPUT_CHARS)}\n[... ${text.length - MAX_OUTPUT_CHARS} more characters cut]`;
}

/** The text the parent model reads: one section per subagent, then the total. */
export function renderResults(results: readonly SubagentResult[], final: boolean): string {
  const sections = results.map((result, index) => {
    const head = `## Subagent ${index + 1}: ${result.label} (${result.model}, ${result.status})`;
    const usage = `Usage: ${formatUsage(result.usage)}${result.toolCalls.length > 0 ? `; tools: ${result.toolCalls.join(", ")}` : ""}`;
    const body = final ? clip(result.output) || (result.question ? "(waiting for your answer)" : "(no answer)") : result.output.slice(-400);
    // The user's question (needs_input) follows the problem line; a question for the lead (ask_lead) sits between the heading and the usage line.
    const asked = result.userQuestion === undefined ? [] : [`Question: ${result.userQuestion}`, ...(result.defaultAnswer === undefined ? [] : [`Default: ${result.defaultAnswer}`])];
    return [head, ...(result.question ? questionLines(result.question) : []), usage, ...(result.error ? [`Problem: ${result.error}`] : []), ...asked, "", body].join("\n");
  });
  const total = results.reduce((sum, result) => sum + result.usage.costUsd, 0);
  const asking = final && results.some((result) => result.status === "needs_input");
  return [...sections, ...(asking ? [NEEDS_INPUT_GUIDANCE] : []), `Total subagent cost: ${formatUsd(total)}`].join("\n\n");
}

/** What the parent reads when a subagent stopped to ask the user something. */
export const NEEDS_INPUT_GUIDANCE =
  "A subagent needs an answer to finish (status needs_input). If you can decide it yourself from what the user already said, hand the task back with the answer; never decide sign-ins, payments or secrets. Otherwise ask the user with ask_user, offering the default as one of the options, and hand the task back with their answer.";

function failure(text: string) {
  return { content: [{ type: "text" as const, text }], details: { results: [], totalCostUsd: 0 } satisfies SubagentDetails, isError: true };
}

/** A task's resolved plan, or why it cannot run. */
type Planned = { ok: true; spec: Omit<SubagentSpec, "projectTrusted" | "thinkingLevel">; result: SubagentResult } | { ok: false; problem: string };

function planTask(
  input: TaskInput,
  index: number,
  agents: readonly AgentDefinition[],
  listed: readonly ListedModel[],
  defaults: { setting?: string; env?: string; parent?: string },
  activeTools: readonly string[]
): Planned {
  const prefix = `Task ${index + 1}`;
  if (input.task.trim() === "") return { ok: false, problem: `${prefix}: the task is empty.` };
  let agent: AgentDefinition | undefined;
  if (input.agent !== undefined && input.agent.trim() !== "") {
    agent = agents.find((candidate) => candidate.name === input.agent!.trim()) ?? agents.find((candidate) => candidate.name.toLowerCase() === input.agent!.trim().toLowerCase());
    if (agent === undefined) return { ok: false, problem: `${prefix}: no agent definition "${input.agent}". Available: ${describeAgents(agents)}.` };
  }
  const chosen = chooseModelName({ task: input.model, agent: agent?.model, ...defaults });
  if (chosen === undefined) return { ok: false, problem: `${prefix}: no model to run on. Name one in the task's "model".` };
  const ids = listed.map((model) => model.id);
  const resolution = resolveModelName(chosen.name, ids);
  if (resolution.status !== "resolved") {
    const from = chosen.source === "task" ? "" : ` (from ${chosen.source === "agent" ? `agent ${agent?.name}` : chosen.source === "setting" ? "/subagent-model" : chosen.source === "env" ? SUBAGENT_MODEL_ENV : "the session"})`;
    return { ok: false, problem: `${prefix}${from}: ${resolutionProblem(resolution)}` };
  }
  const model = listed.find((entry) => entry.id === resolution.id)!;
  const allowed = activeTools.filter((name) => !SUBAGENT_EXCLUDED_TOOLS.includes(name));
  const offered = agent?.tools === undefined ? allowed : allowed.filter((name) => agent!.tools!.includes(name));
  const tools = agent?.excludeTools?.length ? offered.filter((name) => !agent!.excludeTools!.includes(name)) : offered;
  const label = input.name?.trim() || agent?.name || `task ${index + 1}`;
  return {
    ok: true,
    spec: { task: input.task, model, tools, instructions: agent?.systemPrompt || undefined, ...(agent?.source === "host" ? { leadQuestions: true } : {}) },
    result: { label, model: model.id, modelSource: chosen.source, agent: agent?.name, task: input.task, status: "pending", output: "", toolCalls: [], usage: emptyUsage() }
  };
}

/** Ask before running project agent definitions in an untrusted project; refuse without a UI. */
async function approveProjectAgents(used: readonly AgentDefinition[], ctx: ExtensionContext | undefined): Promise<string | undefined> {
  const project = [...new Set(used.filter((agent) => agent.source === "project"))];
  if (project.length === 0 || ctx === undefined || ctx.isProjectTrusted()) return undefined;
  const files = project.map((agent) => `- ${agent.name}: ${agent.filePath}`).join("\n");
  if (!ctx.hasUI) return `Project agent definitions run only in a trusted project, and this one is not trusted:\n${files}\nTrust the project in exp-code's terminal UI, or run the tasks without "agent".`;
  const ok = await ctx.ui.confirm("Run project agent definitions?", `Sources:\n${files}\n\nThese files come from the repository. Run them only for a repository you trust.`);
  return ok ? undefined : "Canceled: the project agent definitions were not approved.";
}

/** The tool's description, with the agent definitions the session can run. */
export function subagentDescription(agents: readonly AgentDefinition[]): string {
  return [
    `Run 1 to ${MAX_SUBAGENT_TASKS} subagents at the same time. Each starts with an empty context, works on its own task with your tools (it cannot spawn subagents or talk to the user; when it needs the user's answer it stops with status needs_input and its question), and returns only its final answer, with its model calls and cost.`,
    'A host agent may instead return a question for you ("Question for you"): answer it by running that agent again with "answer" and its task restated, or ask the user when only they can decide.',
    "Use it to split independent work (reviewing several files, researching several questions, trying alternatives) or to get answers from a particular model.",
    'Each task may set "model": when the user asks for subagents of a model, use that model for each of them, spelled as the user said it. "spawn 3 neon subagents to review X, Y and Z" is three tasks, one per item, each with model "neon". Without a model a task runs on the default subagent model (the user\'s /subagent-model setting, else your own model).',
    "Write every task self-contained: the subagent sees nothing of this conversation.",
    `Agent definitions (run one with "agent"): ${describeAgents(agents)}.`
  ].join(" ");
}

/** The parent session's gateway model id, if it runs on one. */
function parentModel(ctx: ExtensionContext | undefined): string | undefined {
  return ctx?.model?.provider === GATEWAY_PROVIDER_ID ? ctx.model.id : undefined;
}

export function createSubagentTool(pi: Pick<ExtensionAPI, "getActiveTools" | "getThinkingLevel">, options: SubagentToolOptions) {
  const env = options.env ?? process.env;
  const listModels = options.listModels ?? (() => fetchGatewayModels(options.host.gateway, { fetch: options.host.fetch, cacheDir: options.cacheDir }));
  const hosted = hostAgentDefinitions(options.hostAgents ?? []);
  /** The last question each agent of this session asked its lead, so an answer reaches it with the question. */
  const asked = new Map<string, string>();
  const discover = (cwd: string) => {
    const found = options.projectAgents === false && options.userAgentsDir === undefined ? [] : discoverAgentsFor(cwd, options).agents;
    const names = new Set(hosted.map((agent) => agent.name));
    return { agents: [...found.filter((agent) => !names.has(agent.name)), ...hosted] };
  };
  return defineTool({
    name: "subagent",
    label: "Subagent",
    description: subagentDescription(discover(options.host.cwd ?? process.cwd()).agents),
    promptSnippet: "Run parallel subagents, each in its own context and optionally on a named model",
    promptGuidelines: [
      'Use subagent when the user asks for subagents (for example "spawn 3 neon subagents"): one task per subagent, each with the model the user named.',
      "Use subagent to split independent work into parallel tasks; give each task everything it needs, since it sees nothing of this conversation."
    ],
    parameters: subagentSchema,
    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const given = params.tasks as TaskInput[];
      if (given.length === 0) return failure("Give at least one task.");
      // The same task twice in one call runs once; the parent reads which ones were dropped.
      const repeats = repeatedTasks(given);
      const tasks = withoutRepeats(given);
      const dropped = repeats.flatMap((of, index) => of === null ? [] : [`Task ${index + 1} repeats task ${of + 1}${given[index]!.agent ? ` for ${given[index]!.agent}` : ""}, so it was not run.`]);
      if (given.length > MAX_SUBAGENT_TASKS) return failure(`Too many subagents (${given.length}); one call runs at most ${MAX_SUBAGENT_TASKS}. Split the work into several calls.`);
      const cwd = ctx?.cwd ?? options.host.cwd ?? process.cwd();
      const { agents } = discover(cwd);
      const keyOf = (input: TaskInput) => (input.agent ?? input.name ?? "").trim().toLowerCase();
      let listed: ListedModel[];
      try {
        listed = await listModels();
      } catch (error) {
        return failure(`Subagents are unavailable: the gateway's model list could not be read (${(error as Error).message}).`);
      }
      const defaults = {
        setting: options.settingsDir === undefined ? undefined : readSubagentModelSetting(options.settingsDir),
        env: env[SUBAGENT_MODEL_ENV],
        parent: parentModel(ctx)
      };
      const plans = tasks.map((input, index) => planTask(input, index, agents, listed, defaults, pi.getActiveTools()));
      const problems = plans.flatMap((plan) => (plan.ok ? [] : [plan.problem]));
      if (problems.length > 0) return failure(`No subagent was started.\n${problems.join("\n")}`);
      const ready = plans as Extract<Planned, { ok: true }>[];
      for (const [index, plan] of ready.entries()) {
        const answer = tasks[index]!.answer?.trim();
        if (answer) plan.spec = { ...plan.spec, task: answeredTask(plan.spec.task, answer, asked.get(keyOf(tasks[index]!))) };
      }
      const used = ready.flatMap((plan) => agents.filter((agent) => agent.name === plan.result.agent));
      const refusal = await approveProjectAgents(used, ctx);
      if (refusal !== undefined) return failure(refusal);

      const results = ready.map((plan) => plan.result);
      const details = (): SubagentDetails => ({ results: results.map((result) => ({ ...result })), totalCostUsd: results.reduce((sum, result) => sum + result.usage.costUsd, 0) });
      const update = () => onUpdate?.({ content: [{ type: "text", text: renderResults(results, false) }], details: details() });
      const host: SubagentHost = { ...options.host, cwd, maxTurns: options.host.maxTurns ?? DEFAULT_SUBAGENT_MAX_TURNS };
      const thinkingLevel: ThinkingLevel = pi.getThinkingLevel();
      const projectTrusted = ctx?.isProjectTrusted() ?? false;
      await Promise.all(
        ready.map(async (plan, index) => {
          const outcome = await runSubagent(host, { ...plan.spec, thinkingLevel, projectTrusted }, signal, (progress) => {
            Object.assign(results[index]!, progress);
            update();
          });
          Object.assign(results[index]!, outcome);
          update();
        })
      );
      for (const [index, result] of results.entries()) {
        const key = keyOf(tasks[index]!);
        if (!key) continue;
        if (result.question) asked.set(key, result.question.question);
        else asked.delete(key);
      }
      const final = details();
      const failed = results.filter((result) => result.status !== "done" && result.status !== "needs_input").length;
      return {
        content: [{ type: "text", text: [...dropped, renderResults(results, true)].join("\n\n") }],
        details: final,
        ...(failed === results.length ? { isError: true } : {})
      };
    }
  });
}

function discoverAgentsFor(cwd: string, options: SubagentToolOptions) {
  const found = discoverAgents(cwd, options.userAgentsDir);
  return options.projectAgents === false ? { agents: found.agents.filter((agent) => agent.source !== "project") } : found;
}
