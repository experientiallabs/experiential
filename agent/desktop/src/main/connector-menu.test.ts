import { expect, it } from "vitest";
import type { HostTool } from "../../../src/runner/host-tools.js";
import { callMeta, toolMenu } from "./connector-menu.js";
import { schemaProblem } from "./connector-schema.js";
import type { ConnectorSession } from "./connector-tools.js";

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
  expect(JSON.parse(await callMeta(menu, "describe_tool", { name: "mcp__tracker__item_7" }, new AbortController().signal, async () => true) as string)).toMatchObject({ name: "mcp__tracker__item_7" });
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
