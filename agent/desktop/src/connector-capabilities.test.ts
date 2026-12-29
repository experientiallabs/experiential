import { expect, it } from "vitest";
import { capabilityDelta, serverCapabilities, toolChanges } from "./connector-capabilities.js";

it("states a server's capabilities by name only and diffs two declarations", () => {
  const before = serverCapabilities({ transport: "stdio", command: "npx", args: ["-y", "mail-mcp"], env: { MAIL_PASSWORD: "hunter2" } });
  expect(before).toEqual({ command: "npx -y mail-mcp", env: ["MAIL_PASSWORD"], headers: [] });
  const after = serverCapabilities({ transport: "stdio", command: "npx", args: ["-y", "mail-mcp@2"], env: { MAIL_TOKEN: "t" } });
  expect(capabilityDelta(before, after)).toEqual([
    { kind: "command", before: "npx -y mail-mcp", after: "npx -y mail-mcp@2" }, { kind: "env", added: ["MAIL_TOKEN"], removed: ["MAIL_PASSWORD"] }]);
  expect(capabilityDelta(before, before)).toEqual([]);
  const web = serverCapabilities({ transport: "http", url: "https://a.example/mcp", headers: { Authorization: "x" } });
  expect(capabilityDelta(undefined, web)).toEqual([{ kind: "url", after: "https://a.example/mcp" }, { kind: "headers", added: ["Authorization"], removed: [] }]);
  expect(JSON.stringify([before, after, web])).not.toMatch(/hunter2/);
});

it("diffs tool lists by name and digest", () => {
  expect(toolChanges({ a: "1", b: "2" }, { a: "1", b: "3", c: "4" }, 5)).toEqual({ added: ["c"], removed: [], changed: ["b"], at: 5 });
  expect(toolChanges({ a: "1" }, { a: "1" }, 5)).toBeNull();
  expect(toolChanges({ a: "1", gone: "2" }, { a: "1" }, 5)).toEqual({ added: [], removed: ["gone"], changed: [], at: 5 });
});
