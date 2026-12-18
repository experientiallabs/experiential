import { mkdirSync, writeFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ToolDefinition } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { type FakeGateway, type FakeTurn, startFakeGateway } from "../testing/fake-gateway.js";
import { readEventLog } from "./event-log.js";
import type { RunEvent, RunSpec } from "./protocol.js";
import { runOnce } from "./runner.js";

let root: string;
let sessionDir: string;
let workDir: string;
let gateway: FakeGateway;
const runId = "aaaaaaaa-2222-3333-4444-555555555555";
const runDir = () => join(sessionDir, "runs", runId);

function writeSpec(overrides: Partial<RunSpec> = {}): void {
  const spec: RunSpec = {
    runId, sessionId: "s", model: "fake-model", prompt: "do the thing", attachments: [], vision: false, reasoningEffort: null,
    webSearch: true, gatewayBaseUrl: gateway.baseUrl, maxTurns: 40, deadline: Date.now() + 60_000, callbackUrl: null, restored: false, ...overrides
  };
  mkdirSync(runDir(), { recursive: true });
  writeFileSync(join(runDir(), "run.json"), JSON.stringify(spec));
}
const events = (): RunEvent[] => readEventLog(join(runDir(), "events.jsonl"));
const names = (body: Record<string, unknown>) => ((body.tools as { function: { name: string } }[]) ?? []).map((tool) => tool.function.name);

function hostTool(name: string, readOnly: boolean, calls: string[]): ToolDefinition {
  return {
    name, label: name, description: `The ${name} tool.`, parameters: Type.Object({}), annotations: { readOnlyHint: readOnly },
    execute: async () => { calls.push(name); return { content: [{ type: "text" as const, text: "done" }], details: {} }; }
  } as unknown as ToolDefinition;
}

function run(turns: FakeTurn[], hostTools: ToolDefinition[] = []) {
  gateway.script(turns);
  return runOnce({ sessionDir, workDir, runId, apiKey: "xpl_run", localDesktop: true, hostTools });
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "exp-code-runner-policy-"));
  sessionDir = join(root, "session");
  workDir = join(root, "work");
  mkdirSync(workDir, { recursive: true });
  gateway = await startFakeGateway();
});

afterEach(async () => {
  await gateway.close();
  await rm(root, { recursive: true, force: true });
});

describe("runner tool policy", () => {
  it("lists every tool without a policy and reports what it listed", async () => {
    writeSpec();
    expect(await run([{ text: "ok" }], [hostTool("github_get_commit", true, [])])).toBe("complete");
    const listed = names(gateway.completions()[0]!);
    expect(listed).toEqual(expect.arrayContaining(["web_search", "web_fetch", "todo_write", "github_get_commit"]));
    const report = events().find((event) => event.type === "tools");
    expect(report).toBeDefined();
    const tools = (report as Extract<RunEvent, { type: "tools" }>).tools;
    expect(tools.map((tool) => tool.name)).toEqual(listed);
    expect(tools.find((tool) => tool.name === "github_get_commit")).toMatchObject({ host: true });
    expect(tools.every((tool) => tool.chars > tool.name.length)).toBe(true);
  });

  it("removes denied tools, by name and by prefix, host tools included", async () => {
    writeSpec({ toolPolicy: { deny: ["web_search", "web_fetch", "github_*"] } });
    await run([{ text: "ok" }], [hostTool("github_get_commit", true, []), hostTool("slack_send_message", false, [])]);
    const listed = names(gateway.completions()[0]!);
    expect(listed).not.toEqual(expect.arrayContaining(["web_search"]));
    expect(listed.filter((name) => name.startsWith("web_") || name.startsWith("github_"))).toEqual([]);
    expect(listed).toContain("slack_send_message");
  });

  it("lists only allowed tools, and none for an empty allow list", async () => {
    writeSpec({ toolPolicy: { allow: ["todo_write", "slack_*"], deny: ["slack_send_message"] } });
    await run([{ text: "ok" }], [hostTool("slack_read_channel", true, []), hostTool("slack_send_message", false, [])]);
    expect(names(gateway.completions()[0]!).sort()).toEqual(["slack_read_channel", "todo_write"]);
    writeSpec({ toolPolicy: { allow: [] } });
    await run([{ text: "ok" }]);
    expect(names(gateway.completions()[1]!)).toEqual([]);
  });

  it("keeps only the read tools and the granted tools of a scoped prefix", async () => {
    const calls: string[] = [];
    writeSpec({ toolPolicy: { scopes: [{ prefix: "github_", readOnly: true }, { prefix: "slack_", allow: ["slack_read_channel"] }] } });
    await run([{ text: "ok" }], ["github_get_commit", "github_create_issue", "slack_read_channel", "slack_send_message"].map((name, index) => hostTool(name, index % 2 === 0, calls)));
    const listed = names(gateway.completions()[0]!);
    expect(listed).toEqual(expect.arrayContaining(["github_get_commit", "slack_read_channel"]));
    expect(listed).not.toContain("github_create_issue");
    expect(listed).not.toContain("slack_send_message");
  });

  it("refuses a call to a tool the policy removed, even if the model names it", async () => {
    const calls: string[] = [];
    writeSpec({ toolPolicy: { deny: ["github_create_issue"] } });
    await run([{ calls: [{ name: "github_create_issue", arguments: {} }] }, { text: "ok" }], [hostTool("github_create_issue", false, calls)]);
    expect(calls).toEqual([]);
  });

  it("ends the run with a limit status once its tool calls pass the cap", async () => {
    writeSpec({ toolPolicy: { maxToolCalls: 2 } });
    const loop = Array.from({ length: 6 }, () => ({ calls: [{ name: "todo_write", arguments: { todos: [{ content: "Loop", status: "in_progress" }] } }] }));
    expect(await run([...loop, { text: "never" }])).toBe("limit");
    const log = events();
    expect(log.filter((event) => event.type === "tool_start").length).toBeLessThanOrEqual(3);
    expect(log.find((event) => event.type === "error")).toMatchObject({ code: "tool_call_limit", message: expect.stringContaining("2 tool calls") });
    expect(log.at(-1)).toMatchObject({ type: "run_end", status: "limit" });
  });

  it("refuses a malformed policy before calling the model", async () => {
    writeSpec({ toolPolicy: { allow: ["mcp:*:bad"] } });
    expect(await run([{ text: "ok" }])).toBe("error");
    expect(gateway.completions()).toHaveLength(0);
    expect(events().find((event) => event.type === "error")).toMatchObject({ code: "invalid_run_spec" });
  });
});
