import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { type FakeGateway, startFakeGateway } from "../testing/fake-gateway.js";
import { PROJECT_AGENTS_DIR } from "./agents.js";
import { writeSubagentModelSetting } from "./settings.js";
import { createSubagentTool, MAX_SUBAGENT_TASKS, type SubagentDetails, type SubagentToolOptions, subagentDescription } from "./tool.js";

const MODELS = ["gemini-4-neon", "gemini-4-argon", "gemini-3.5-flash", "gemini-3.5-flash-lite", "experiential-large"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

let root: string;
let cwd: string;
let agentDir: string;
let gateway: FakeGateway;

beforeEach(async () => {
  root = mkdtempSync(join(tmpdir(), "exp-code-subagent-"));
  cwd = join(root, "work");
  agentDir = join(root, "home", "agent");
  mkdirSync(cwd, { recursive: true });
  mkdirSync(agentDir, { recursive: true });
  gateway = await startFakeGateway([], MODELS);
});

afterEach(async () => {
  await gateway.close();
  rmSync(root, { recursive: true, force: true });
});

type Outcome = { content: { type: string; text?: string }[]; details: SubagentDetails; isError?: boolean };

const parentPi = { getActiveTools: () => ["read", "bash", "subagent", "ask_user"], getThinkingLevel: () => "off" as const };

function tool(extra: Partial<SubagentToolOptions> = {}) {
  return createSubagentTool(parentPi, {
    host: { cwd, agentDir, gateway: { kind: "hosted", baseUrl: gateway.baseUrl, apiKey: "xpl_parent", headers: { "x-trace": "parent" } }, wire: "openai-completions" },
    cacheDir: join(root, "cache"),
    settingsDir: agentDir,
    userAgentsDir: join(root, "home", "agents"),
    env: {},
    ...extra
  });
}

function context(parent = "experiential-large", trusted = false) {
  return { cwd, hasUI: false, model: { provider: "experiential", id: parent }, isProjectTrusted: () => trusted };
}

async function run(params: Record<string, unknown>, options: { signal?: AbortSignal; extra?: Partial<SubagentToolOptions>; ctx?: unknown; updates?: unknown[] } = {}): Promise<Outcome> {
  const execute = tool(options.extra).execute as unknown as (id: string, params: unknown, signal: AbortSignal | undefined, onUpdate: (update: unknown) => void, ctx: unknown) => Promise<Outcome>;
  return execute("call", params, options.signal, (update) => options.updates?.push(update), options.ctx ?? context());
}

const text = (outcome: Outcome) => outcome.content.map((part) => part.text ?? "").join("");
const requestedModels = () => gateway.completions().map((body) => body.model as string).sort();

describe("subagent", () => {
  it("runs each task as its own subagent on the model it names, with the parent's key, and reports usage", async () => {
    gateway.script([{ text: "hello", cost: 0.002 }, { text: "hello", cost: 0.003 }]);
    const updates: unknown[] = [];
    const outcome = await run({ tasks: [{ task: "Say hello", model: "neon" }, { task: "Say hello", model: "neon" }] }, { updates });
    expect(outcome.isError).toBeUndefined();
    expect(requestedModels()).toEqual(["gemini-4-neon", "gemini-4-neon"]);
    const calls = gateway.requests.filter((request) => request.path === "/v1/chat/completions");
    for (const call of calls) {
      expect(call.headers.authorization).toBe("Bearer xpl_parent");
      expect(call.headers["x-trace"]).toBe("parent");
      // Each subagent starts from an empty context: only its own system prompt and task.
      const messages = (call.body as { messages: { role: string; content: unknown }[] }).messages;
      expect(messages.map((message) => message.role)).toEqual(["system", "user"]);
      expect(JSON.stringify(messages[0]!.content)).toMatch(/You are a subagent/);
      // Its tools are the parent's, without subagent or ask_user.
      const names = ((call.body as { tools?: { function: { name: string } }[] }).tools ?? []).map((entry) => entry.function.name).sort();
      expect(names).toEqual(["bash", "read"]);
    }
    expect(outcome.details.results.map((result) => [result.model, result.modelSource, result.status, result.output, result.usage.turns])).toEqual([
      ["gemini-4-neon", "task", "done", "hello", 1],
      ["gemini-4-neon", "task", "done", "hello", 1]
    ]);
    expect(outcome.details.totalCostUsd).toBeCloseTo(0.005, 6);
    expect(text(outcome)).toMatch(/## Subagent 1: task 1 \(gemini-4-neon, done\)\nUsage: 1 model call, 50 in \/ 5 out tokens/);
    expect(text(outcome)).toMatch(/Total subagent cost: \$0\.0050/);
    expect(updates.length).toBeGreaterThan(0);
  });

  it("runs a host-supplied agent with its instructions and model, without reading agent files", async () => {
    gateway.script([{ text: "Ada here: the plan is ready." }]);
    const hostAgents = [{ name: "ada", description: "Plans the work", model: "argon", systemPrompt: "You are Ada, a careful planner." }];
    const description = tool({ hostAgents, userAgentsDir: undefined, projectAgents: false }).description;
    expect(description).toContain("ada (host, model argon): Plans the work");
    const outcome = await run({ tasks: [{ task: "Plan the launch", agent: "Ada" }] }, { extra: { hostAgents, userAgentsDir: undefined, projectAgents: false } });
    expect(outcome.details.results[0]).toMatchObject({ label: "ada", agent: "ada", model: "gemini-4-argon", modelSource: "agent", status: "done", output: "Ada here: the plan is ready." });
    const system = (gateway.completions()[0] as { messages: { role: string; content: unknown }[] }).messages[0]!;
    expect(JSON.stringify(system.content)).toContain("You are Ada, a careful planner.");
  });

  it("lets a host agent ask its lead, and gives it the question and the answer on the next delegation", async () => {
    const hostAgents = [{ name: "ada", description: "Plans the work", systemPrompt: "You are Ada." }];
    const extra = { hostAgents, userAgentsDir: undefined, projectAgents: false };
    const execute = tool(extra).execute as unknown as (id: string, params: unknown, signal: AbortSignal | undefined, onUpdate: (update: unknown) => void, ctx: unknown) => Promise<Outcome>;
    gateway.script([{ calls: [{ name: "ask_lead", arguments: { question: "Which tone?", options: ["Formal", "Casual"] } }] }]);
    const asked = await execute("call", { tasks: [{ task: "Draft the post", agent: "ada" }] }, undefined, () => {}, context());
    const first = gateway.completions()[0] as { tools?: { function: { name: string } }[]; messages: { content: unknown }[] };
    expect((first.tools ?? []).map((entry) => entry.function.name).sort()).toEqual(["ask_lead", "bash", "read"]);
    expect(JSON.stringify(first.messages[0]!.content)).toContain("Asking your lead");
    expect(asked.details.results[0]).toMatchObject({ status: "done", question: { question: "Which tone?", options: ["Formal", "Casual"] } });
    expect(text(asked)).toContain('## Subagent 1: ada (experiential-large, done)\nQuestion for you: Which tone?\nOptions: ["Formal","Casual"]\nUsage: ');
    expect(text(asked)).toContain("(waiting for your answer)");
    // Only one model call: the question ended the run.
    expect(gateway.completions()).toHaveLength(1);

    gateway.script([{ text: "Drafted, formal." }]);
    const answered = await execute("call", { tasks: [{ task: "Draft the post", agent: "ada", answer: "Formal" }] }, undefined, () => {}, context());
    expect(answered.details.results[0]).toMatchObject({ status: "done", output: "Drafted, formal.", task: "Draft the post" });
    expect(answered.details.results[0]!.question).toBeUndefined();
    const second = gateway.completions().at(-1) as { messages: { role: string; content: unknown }[] };
    expect(JSON.stringify(second.messages.at(-1)!.content)).toContain("Earlier you asked your lead: Which tone?\\nYour lead answered: Formal");
    // Agents that are not the host's get no ask_lead.
    gateway.script([{ text: "ok" }]);
    await execute("call", { tasks: [{ task: "x" }] }, undefined, () => {}, context());
    expect(((gateway.completions().at(-1) as { tools?: { function: { name: string } }[] }).tools ?? []).map((entry) => entry.function.name).sort()).toEqual(["bash", "read"]);
  });

  it("runs a subagent's tool calls in its working directory", async () => {
    writeFileSync(join(cwd, "notes.txt"), "the secret word is plum");
    gateway.script([{ calls: [{ name: "read", arguments: { path: "notes.txt" } }] }, { text: "plum" }]);
    const outcome = await run({ tasks: [{ task: "Read notes.txt", model: "argon", name: "reader" }] });
    expect(outcome.details.results[0]).toMatchObject({ label: "reader", model: "gemini-4-argon", status: "done", output: "plum", toolCalls: ["read"] });
    const second = gateway.completions()[1] as { messages: { role: string; content: unknown }[] };
    expect(JSON.stringify(second.messages)).toContain("the secret word is plum");
  });

  it("starts nothing when a model is ambiguous or unknown, and names the close matches", async () => {
    const outcome = await run({ tasks: [{ task: "a", model: "flash" }, { task: "b", model: "gemini-4-nean" }, { task: "c", model: "neon" }] });
    expect(outcome.isError).toBe(true);
    expect(text(outcome)).toMatch(/^No subagent was started\./);
    expect(text(outcome)).toMatch(/Task 1: Model "flash" matches several models: gemini-3\.5-flash, gemini-3\.5-flash-lite/);
    expect(text(outcome)).toMatch(/Task 2: The gateway lists no model "gemini-4-nean"\. Close matches: gemini-4-neon/);
    expect(gateway.completions()).toHaveLength(0);
  });

  it(`runs at most ${MAX_SUBAGENT_TASKS} subagents in one call`, async () => {
    const tasks = Array.from({ length: MAX_SUBAGENT_TASKS + 1 }, (_, index) => ({ task: `t${index}` }));
    const outcome = await run({ tasks });
    expect(outcome.isError).toBe(true);
    expect(text(outcome)).toMatch(/Too many subagents \(9\); one call runs at most 8/);
    expect(gateway.completions()).toHaveLength(0);
  });

  it("takes the default model from the agent definition, the setting, the environment, then the parent", async () => {
    const agents = join(root, "home", "agents");
    mkdirSync(agents, { recursive: true });
    writeFileSync(join(agents, "reviewer.md"), "---\nname: reviewer\ndescription: Reviews\nmodel: argon\ntools: read\n---\nReview it.\n");
    const plan = async (task: Record<string, unknown>, env: NodeJS.ProcessEnv = {}) => {
      gateway.script([{ text: "ok" }]);
      const outcome = await run({ tasks: [task] }, { extra: { env } });
      return [outcome.details.results[0]!.model, outcome.details.results[0]!.modelSource];
    };
    expect(await plan({ task: "x" })).toEqual(["experiential-large", "parent"]);
    expect(await plan({ task: "x" }, { EXP_CODE_SUBAGENT_MODEL: "flash-lite" })).toEqual(["gemini-3.5-flash-lite", "env"]);
    writeSubagentModelSetting(agentDir, "gemini-4-neon");
    expect(await plan({ task: "x" }, { EXP_CODE_SUBAGENT_MODEL: "flash-lite" })).toEqual(["gemini-4-neon", "setting"]);
    expect(await plan({ task: "x", agent: "reviewer" }, { EXP_CODE_SUBAGENT_MODEL: "flash-lite" })).toEqual(["gemini-4-argon", "agent"]);
    expect(await plan({ task: "x", agent: "reviewer", model: "experiential-large" })).toEqual(["experiential-large", "task"]);
    // The definition narrows the tools and adds its instructions.
    const last = gateway.completions().at(-1) as { tools?: { function: { name: string } }[]; messages: { content: unknown }[] };
    expect((last.tools ?? []).map((entry) => entry.function.name)).toEqual(["read"]);
    expect(JSON.stringify(last.messages[0]!.content)).toContain("Review it.");
  });

  it("gives an agent definition with an empty tool list no tools", async () => {
    const agents = join(root, "home", "agents");
    mkdirSync(agents, { recursive: true });
    writeFileSync(join(agents, "thinker.md"), "---\nname: thinker\ndescription: Thinks\ntools: []\n---\nThink.\n");
    gateway.script([{ text: "thought" }]);
    const outcome = await run({ tasks: [{ task: "x", agent: "thinker" }] });
    expect(outcome.details.results[0]).toMatchObject({ status: "done", output: "thought" });
    expect((gateway.completions()[0] as { tools?: unknown[] }).tools ?? []).toEqual([]);
  });

  it("keeps a host agent's excluded tools from it even though the parent has them", async () => {
    const hostAgents = [{ name: "ada", description: "Plans", systemPrompt: "You are Ada.", excludeTools: ["bash"] }];
    gateway.script([{ text: "planned" }]);
    const outcome = await run({ tasks: [{ task: "x", agent: "ada" }] }, { extra: { hostAgents, userAgentsDir: undefined, projectAgents: false } });
    expect(outcome.details.results[0]).toMatchObject({ status: "done" });
    const names = ((gateway.completions()[0] as { tools?: { function?: { name?: string } }[] }).tools ?? []).map((entry) => entry.function?.name);
    expect(names).toContain("read");
    expect(names).not.toContain("bash");
  });

  it("refuses an unknown agent definition, and a project one in an untrusted project without a UI", async () => {
    expect(text(await run({ tasks: [{ task: "x", agent: "nobody" }] }))).toMatch(/Task 1: no agent definition "nobody"\. Available: none\./);
    const project = join(cwd, PROJECT_AGENTS_DIR);
    mkdirSync(project, { recursive: true });
    writeFileSync(join(project, "local.md"), "---\nname: local\ndescription: Repo agent\n---\nDo repo things.\n");
    const refused = await run({ tasks: [{ task: "x", agent: "local" }] });
    expect(refused.isError).toBe(true);
    expect(text(refused)).toMatch(/run only in a trusted project/);
    expect(gateway.completions()).toHaveLength(0);
    gateway.script([{ text: "ran" }]);
    const trusted = await run({ tasks: [{ task: "x", agent: "local" }] }, { ctx: context("experiential-large", true) });
    expect(trusted.details.results[0]).toMatchObject({ agent: "local", status: "done", output: "ran" });
  });

  it("stops every subagent when the call is aborted", async () => {
    gateway.script([{ text: "slow", delayMs: 10_000 }, { text: "slow", delayMs: 10_000 }]);
    const controller = new AbortController();
    setTimeout(() => controller.abort(), 300);
    const started = Date.now();
    const outcome = await run({ tasks: [{ task: "a", model: "neon" }, { task: "b", model: "argon" }] }, { signal: controller.signal });
    expect(Date.now() - started).toBeLessThan(5_000);
    expect(outcome.details.results.map((result) => result.status)).toEqual(["aborted", "aborted"]);
    expect(outcome.isError).toBe(true);
  });

  it("stops a subagent at its model call limit", async () => {
    gateway.script([{ calls: [{ name: "read", arguments: { path: "a" } }] }, { calls: [{ name: "read", arguments: { path: "b" } }] }, { text: "late" }]);
    const outcome = await run({ tasks: [{ task: "loop", model: "neon" }] }, { extra: { host: { cwd, agentDir, gateway: { kind: "hosted", baseUrl: gateway.baseUrl, apiKey: "k" }, wire: "openai-completions", maxTurns: 1 } } });
    expect(outcome.details.results[0]).toMatchObject({ status: "limit", error: "Stopped after 1 model calls." });
    expect(gateway.completions()).toHaveLength(1);
  });

  it("returns a teammate's question as needs_input, with its default, and tells the parent to ask the user", async () => {
    gateway.script([{ text: "I drafted two names.\nNEEDS INPUT: Which name should the launch use?\nDefault: Comet" }]);
    const outcome = await run({ tasks: [{ task: "Name the launch", model: "neon" }] });
    expect(outcome.isError).toBeUndefined();
    expect(outcome.details.results[0]).toMatchObject({ status: "needs_input", userQuestion: "Which name should the launch use?", defaultAnswer: "Comet" });
    expect(text(outcome)).toMatch(/## Subagent 1: task 1 \(gemini-4-neon, needs_input\)\nUsage: [^\n]*\nQuestion: Which name should the launch use\?\nDefault: Comet/);
    expect(text(outcome)).toContain("ask the user with ask_user");
    expect(JSON.stringify((gateway.completions()[0] as { messages: { content: unknown }[] }).messages[0]!.content)).toContain("NEEDS INPUT: <your question>");
  });

  it("runs a task handed twice to the same agent in one call once, and names the dropped one", async () => {
    gateway.script([{ text: "Ada: researched." }]);
    const extra = { hostAgents: [{ name: "ada", description: "Researches", systemPrompt: "You are Ada." }], userAgentsDir: undefined, projectAgents: false };
    const outcome = await run({ tasks: [{ task: "Research the market.", agent: "ada" }, { task: "research the market", agent: "Ada" }] }, { extra });
    expect(gateway.completions()).toHaveLength(1);
    expect(outcome.details.results.map((result) => result.output)).toEqual(["Ada: researched."]);
    expect(text(outcome)).toMatch(/^Task 2 repeats task 1 for Ada, so it was not run\.\n\n## Subagent 1: ada/);
  });

  it("says why when the gateway's models cannot be read", async () => {
    const outcome = await run({ tasks: [{ task: "x" }] }, { extra: { listModels: async () => Promise.reject(new Error("offline")) } });
    expect(outcome.isError).toBe(true);
    expect(text(outcome)).toBe("Subagents are unavailable: the gateway's model list could not be read (offline).");
  });

  it("tells the model to give each requested subagent the model the user named", () => {
    const description = subagentDescription([]);
    expect(description).toContain('"spawn 3 neon subagents to review X, Y and Z" is three tasks, one per item, each with model "neon"');
    expect(description).not.toMatch(/[\u2013\u2014]/);
  });
});
