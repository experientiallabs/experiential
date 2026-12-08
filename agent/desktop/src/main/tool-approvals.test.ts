import { expect, it } from "vitest";
import type { ToolRequest } from "../shared.js";
import { ToolApprovals } from "./tool-approvals.js";

const chat = { id: "1", title: "First chat" };
const request = { provider: "local", account: "/workspace", tool: "read", arguments: { path: "first" } } satisfies ToolRequest;
const signal = new AbortController().signal;

it.each([true, false])("uses one decision (%s) for concurrent first calls, separate from other tools and chats", async approved => {
  const approvals = new ToolApprovals(() => {});
  const first = approvals.confirm(chat, request, signal);
  const id = approvals.current()!.id;
  const otherTool = approvals.confirm(chat, { ...request, tool: "write" }, signal);
  const second = approvals.confirm(chat, { ...request, arguments: { path: "second" } }, signal);
  const otherChat = approvals.confirm({ ...chat, id: "2" }, request, signal);
  expect(approvals.current()!.id).toBe(id);
  approvals.decide(id, approved);
  expect(await Promise.all([first, second])).toEqual([approved, approved]);
  expect(approvals.current()?.tool).toBe("write");
  approvals.decide(approvals.current()!.id, true);
  expect(await otherTool).toBe(true);
  expect(approvals.current()?.tool).toBe("read");
  approvals.decide(approvals.current()!.id, false);
  expect(await otherChat).toBe(false);
  const next = approvals.confirm(chat, request, signal);
  if (!approved) approvals.decide(approvals.current()!.id, false);
  expect(await next).toBe(approved);
  expect(approvals.current()).toBeNull();
});

it("withdraws a cancelled request, rejects stale decisions and forgets grants on reset", async () => {
  const approvals = new ToolApprovals(() => {});
  const stop = new AbortController();
  const first = approvals.confirm(chat, request, stop.signal);
  const id = approvals.current()!.id;
  const second = approvals.confirm(chat, { ...request, arguments: { path: "second" } }, signal);
  stop.abort();
  expect(await first).toBe(false);
  expect(() => approvals.decide(id, true)).toThrow("no longer active");
  expect(approvals.current()?.arguments).toEqual({ path: "second" });
  approvals.decide(approvals.current()!.id, true);
  expect(await second).toBe(true);
  approvals.clear();
  const pending = approvals.confirm(chat, request, signal);
  expect(approvals.current()?.tool).toBe("read");
  approvals.clear(chat.id);
  expect(await pending).toBe(false);
});
