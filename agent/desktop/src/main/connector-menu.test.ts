import { afterEach, expect, it } from "vitest";
import type { HostTool } from "../../../src/runner/host-tools.js";
import { untrustedText } from "../../../src/runner/untrusted-text.js";
import { callMeta, MAX_LISTED_OUTWARD, MODEL_TOOL_CAP, toolMenu } from "./connector-menu.js";
import { closeServers, startServer } from "./connector-fake-server.js";
import { openRemoteSession, RemoteOAuthStore } from "./remote-connectors.js";
import { ToolApprovals, type ConfirmTool } from "./tool-approvals.js";
import { schemaProblem } from "./connector-schema.js";
import type { ConnectorSession } from "./connector-tools.js";

afterEach(closeServers);

function session(server: string, count: number, extra: HostTool[] = [], wrappable = true): ConnectorSession & { calls: string[] } {
  const calls: string[] = [];
  const tools: HostTool[] = [...Array.from({ length: count }, (_, n) => ({ name: `mcp__${server}__item_${n}`, description: `[${server}] Look up item ${n}`, schema: { type: "object" }, readOnly: true })), ...extra];
  return { tools, wrappable, calls, close: async () => {}, async call(name) { calls.push(name); return "ran " + name; } };
}

it("lists small servers directly and wraps a big one behind search, describe and call", async () => {
  const small = session("docs", 3);
  const big = session("tracker", 60, [{ name: "mcp__tracker__send_message", description: "[tracker] Send a message", schema: { type: "object" }, readOnly: false }]);
  const menu = toolMenu([small, big]);
  expect(menu.wrapped).toEqual(["tracker"]);
  expect(menu.listed.map(tool => tool.name)).toEqual([...small.tools.map(tool => tool.name), "mcp__tracker__send_message", "search_tools", "describe_tool", "call_tool"]);
  expect(await callMeta(menu, "search_tools", { query: "item 42" }, new AbortController().signal, async () => true)).toContain("mcp__tracker__item_42");
  expect(JSON.parse(untrustedText(await callMeta(menu, "describe_tool", { name: "mcp__tracker__item_7" }, new AbortController().signal, async () => true) as string))).toMatchObject({ name: "mcp__tracker__item_7" });
  await expect(callMeta(menu, "call_tool", { name: "mcp__tracker__item_7", arguments: {} }, new AbortController().signal, async () => true)).resolves.toBe("ran mcp__tracker__item_7");
  await expect(callMeta(menu, "call_tool", { name: "nope", arguments: {} }, new AbortController().signal, async () => true)).rejects.toThrow("search_tools");
  expect(await callMeta(menu, "echo", {}, new AbortController().signal, async () => true)).toBeUndefined();
});

it("stays off with an explicit tool selection, never wraps built-in tools, and wraps to fit the model's cap", () => {
  const big = session("tracker", 60);
  expect(toolMenu([big], { explicitSelection: true }).listed).toHaveLength(60);
  expect(toolMenu([session("github", 60, [], false)]).wrapped).toEqual([]);
  // Three servers of 35 tools each fit alone but not together (the cap leaves 101 for host tools).
  const menu = toolMenu([session("a", 35), session("b", 35), session("c", 35)]);
  expect(menu.wrapped).toHaveLength(1);
  expect(menu.listed.length).toBeLessThanOrEqual(101 + 3);
});

it("checks arguments against the schema and names the first problem", () => {
  const schema = { type: "object", properties: { title: { type: "string", minLength: 1 }, count: { type: "integer", minimum: 1 }, tags: { type: "array", items: { type: "string" } }, kind: { enum: ["bug", "task"] } }, required: ["title"], additionalProperties: false };
  expect(schemaProblem({ title: "x", count: 2, tags: ["a"], kind: "bug" }, schema)).toBeNull();
  expect(schemaProblem({}, schema)).toBe("title is required");
  expect(schemaProblem({ title: 3 }, schema)).toBe("title should be string, not integer");
  expect(schemaProblem({ title: "x", count: 0 }, schema)).toBe("count should be at least 1");
  expect(schemaProblem({ title: "x", tags: ["a", 2] }, schema)).toBe("tags[1] should be string, not integer");
  expect(schemaProblem({ title: "x", kind: "epic" }, schema)).toMatch(/kind should be one of/);
  expect(schemaProblem({ title: "x", extra: 1 }, schema)).toBe("extra is not a parameter of this tool");
  expect(schemaProblem({ n: 1.5 }, { type: "object", properties: { n: { type: "number" } } })).toBeNull();
  expect(schemaProblem({ v: null }, { type: "object", properties: { v: { anyOf: [{ type: "string" }, { type: "null" }] } } })).toBeNull();
});

const sender = (server: string, n: number, timeoutMs?: number): HostTool => ({ name: `mcp__${server}__send_item_${n}`, description: `[${server}] Send item ${n}`, schema: { type: "object" }, readOnly: false, ...(timeoutMs ? { timeoutMs } : {}) });

it("keeps a bounded number of outward tools listed and leaves the rest reachable through call_tool", async () => {
  const mail = session("mail", 0, Array.from({ length: 130 }, (_, n) => sender("mail", n)));
  const menu = toolMenu([mail]);
  expect(menu.wrapped).toEqual(["mail"]);
  // The runner's own tools take part of the model's cap, so the connector menu must leave room for them.
  expect(menu.listed.length).toBeLessThanOrEqual(MODEL_TOOL_CAP - 24);
  expect(menu.listed.filter(tool => tool.name.includes("send_item")).length).toBe(MAX_LISTED_OUTWARD);
  expect(menu.listed.some(tool => tool.name === "mcp__mail__send_item_129")).toBe(false);
  await expect(callMeta(menu, "call_tool", { name: "mcp__mail__send_item_129", arguments: {} }, new AbortController().signal, async () => true)).resolves.toBe("ran mcp__mail__send_item_129");
  // Beside other servers listed directly, the retained outward tools shrink to the room left.
  const crowded = toolMenu([session("docs", 95, [], false), mail]);
  expect(crowded.listed.length).toBeLessThanOrEqual(MODEL_TOOL_CAP - 24);
});

it("gives call_tool the longest call limit of the tools it reaches", () => {
  const slow = session("archive", 50, [sender("archive", 0, 20 * 60_000), sender("archive", 1, 45 * 60_000)]);
  const call = toolMenu([session("docs", 2), slow]).listed.find(tool => tool.name === "call_tool");
  expect(call?.timeoutMs).toBe(45 * 60_000);
  // Without a configured limit the wrapper keeps the runner's default wait, like a directly listed tool.
  expect(toolMenu([session("plain", 50)]).listed.find(tool => tool.name === "call_tool")?.timeoutMs).toBeUndefined();
});

it("asks for every send behind call_tool exactly as for a listed one: allow once only, every time", async () => {
  const server = await startServer(false, { sendTools: 130 });
  const remote = await openRemoteSession({ id: "mailer", name: "Mailer", url: server.base + "/mcp" },
    { namespace: "mailer", label: "Work", connectionId: "conn-1", configHash: "hash-1" }, RemoteOAuthStore.memory(), new AbortController().signal);
  const approvals = new ToolApprovals(() => {});
  const confirm: ConfirmTool = (request, signal) => approvals.confirm({ id: "chat", title: "Chat" }, request, signal);
  const menu = toolMenu([remote]);
  const hidden = "mcp__mailer__send_item_129";
  expect(menu.listed.some(tool => tool.name === hidden)).toBe(false);
  const ask = async () => {
    const call = callMeta(menu, "call_tool", { name: hidden, arguments: {} }, new AbortController().signal, confirm);
    await expect.poll(() => approvals.list().length).toBe(1);
    const review = approvals.list()[0]!;
    expect(review).toMatchObject({ tool: "send_item_129", sensitive: "outbound" });
    expect(review.alwaysAllow).toBeUndefined();
    expect(() => approvals.decide(review.id, "allow-chat")).toThrow("allow it once");
    approvals.decide(review.id, "allow-once");
    return call;
  };
  expect(untrustedText((await ask() as { text: string }).text)).toBe("Done: send_item_129");
  // Allowed once is not allowed for the chat: the next send asks again.
  expect(untrustedText((await ask() as { text: string }).text)).toBe("Done: send_item_129");
  expect(server.calls.map(call => call.name)).toEqual(["send_item_129", "send_item_129"]);
  await remote.close();
});
