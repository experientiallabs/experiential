import { expect, it } from "vitest";
import type { ToolDecision, ToolRequest } from "../shared.js";
import { ToolApprovals } from "./tool-approvals.js";

const chat = { id: "1", title: "First chat" };
const request = { provider: "local" as const, account: "/workspace", tool: "read", arguments: { path: "first" } } satisfies ToolRequest;
const signal = new AbortController().signal;

it.each([true, false])("uses one decision (%s) for concurrent first calls, separate from other tools and chats", async approved => {
  const approvals = new ToolApprovals(() => {});
  const first = approvals.confirm(chat, request, signal);
  const id = approvals.current()!.id;
  const otherTool = approvals.confirm(chat, { ...request, tool: "write" }, signal);
  const second = approvals.confirm(chat, { ...request, arguments: { path: "second" } }, signal);
  const otherChat = approvals.confirm({ ...chat, id: "2" }, request, signal);
  expect(approvals.current()!.id).toBe(id);
  approvals.decide(id, approved ? "allow-chat" : "deny");
  expect(await Promise.all([first, second])).toEqual([approved, approved]);
  expect(approvals.current()?.tool).toBe("write");
  approvals.decide(approvals.current()!.id, "allow-chat");
  expect(await otherTool).toBe(true);
  expect(approvals.current()?.tool).toBe("read");
  approvals.decide(approvals.current()!.id, "deny");
  expect(await otherChat).toBe(false);
  const next = approvals.confirm(chat, request, signal);
  if (!approved) approvals.decide(approvals.current()!.id, "deny");
  expect(await next).toBe(approved);
  expect(approvals.current()).toBeNull();
});

it("allows only the displayed call once, including when identical calls are already queued", async () => {
  const approvals = new ToolApprovals(() => {});
  const first = approvals.confirm(chat, request, signal);
  const firstId = approvals.current()!.id;
  const queued = approvals.confirm(chat, request, signal);
  expect(() => approvals.decide(firstId, "unknown" as ToolDecision)).toThrow("Unknown tool approval decision");
  expect(approvals.current()?.id).toBe(firstId);

  approvals.decide(firstId, "allow-once");
  expect(await first).toBe(true);
  const queuedId = approvals.current()!.id;
  expect(queuedId).not.toBe(firstId);
  expect(() => approvals.decide(firstId, "allow-once")).toThrow("no longer active");
  approvals.decide(queuedId, "deny");
  expect(await queued).toBe(false);

  const later = approvals.confirm(chat, request, signal);
  approvals.decide(approvals.current()!.id, "allow-chat");
  expect(await later).toBe(true);
  expect(await approvals.confirm(chat, request, signal)).toBe(true);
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
  expect(() => approvals.decide(id, "allow-chat")).toThrow("no longer active");
  expect(approvals.current()?.arguments).toEqual({ path: "second" });
  approvals.decide(approvals.current()!.id, "allow-chat");
  expect(await second).toBe(true);
  approvals.clear();
  const pending = approvals.confirm(chat, request, signal);
  expect(approvals.current()?.tool).toBe("read");
  approvals.clear(chat.id);
  expect(await pending).toBe(false);
});

it("keeps one waiting request per conversation answerable while others wait in other conversations", async () => {
  let changes = 0;
  const approvals = new ToolApprovals(() => { changes += 1; });
  const first = approvals.confirm(chat, request, signal);
  const other = approvals.confirm({ id: "2", title: "Second chat" }, { ...request, tool: "write" }, signal);
  const queued = approvals.confirm(chat, { ...request, tool: "edit" }, signal);
  expect(changes).toBe(3);
  expect(approvals.list().map(review => review.conversationId)).toEqual(["1", "2", "1"]);
  expect(approvals.current("2")?.tool).toBe("write");
  // The second chat's request is answered first; the first chat's queued request waits its turn.
  expect(() => approvals.decide(approvals.list()[2]!.id, "allow-once")).toThrow("no longer active");
  approvals.decide(approvals.current("2")!.id, "allow-once");
  expect(await other).toBe(true);
  approvals.decide(approvals.current("1")!.id, "deny");
  expect(await first).toBe(false);
  expect(approvals.current("1")?.tool).toBe("edit");
  approvals.clear("1");
  expect(await queued).toBe(false);
  expect(approvals.list()).toEqual([]);
});
