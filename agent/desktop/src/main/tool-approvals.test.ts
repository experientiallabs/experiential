import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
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

it("never asks for a question to the person or the agent's own plan", async () => {
  const approvals = new ToolApprovals(() => {});
  expect(await approvals.confirm(chat, { ...request, tool: "ask_user", arguments: { question: "Which quarter?" } }, signal)).toBe(true);
  expect(await approvals.confirm(chat, { ...request, tool: "todo_write", arguments: { todos: [] } }, signal)).toBe(true);
  expect(approvals.current()).toBeNull();
  // A connector tool of the same name still asks.
  void approvals.confirm(chat, { provider: "slack", account: "team", tool: "ask_user", arguments: {}, connectionId: "c" }, signal);
  expect(approvals.current(chat.id)?.tool).toBe("ask_user");
  approvals.clear();
});

it("asks for every sensitive call: no chat or saved grant covers it, and only Allow once answers", async () => {
  const dir = await mkdtemp(join(tmpdir(), "approvals-sensitive-"));
  try {
    const approvals = new ToolApprovals(() => {});
    await approvals.persistTo(join(dir, "grants.json"));
    const send = { provider: "slack" as const, providerName: "Slack", account: "Ada", tool: "slack_send_message", arguments: { text: "hi" }, connectionId: "c1", configHash: "h1", sensitive: "outbound" as const };
    const first = approvals.confirm(chat, send, signal);
    const review = approvals.current()!;
    expect(review).toMatchObject({ sensitive: "outbound" });
    expect(review.alwaysAllow).toBeUndefined();
    expect(() => approvals.decide(review.id, "allow-chat")).toThrow("asked each time");
    expect(() => approvals.decide(review.id, "allow-always")).toThrow("asked each time");
    approvals.decide(review.id, "allow-once");
    expect(await first).toBe(true);
    // The approval was for that one call: the next one asks again, even after a saved grant for the same tool.
    const plain = approvals.confirm(chat, { ...send, sensitive: undefined }, signal);
    approvals.decide(approvals.current()!.id, "allow-always");
    expect(await plain).toBe(true);
    const second = approvals.confirm(chat, send, signal);
    expect(approvals.current()).toMatchObject({ sensitive: "outbound" });
    approvals.decide(approvals.current()!.id, "deny");
    expect(await second).toBe(false);
    // The saved grant for the plain call lands on disk; it never covered the outbound one.
    await expect.poll(async () => JSON.parse(await readFile(join(dir, "grants.json"), "utf8").catch(() => "{}")).grants?.length ?? 0).toBe(1);
  } finally { await rm(dir, { recursive: true, force: true }); }
});

it("asks for a write outside the chat's folder even after the tool is allowed for the chat", async () => {
  const approvals = new ToolApprovals(() => {});
  const write = { ...request, tool: "write", arguments: { path: "notes.md" } };
  const inside = approvals.confirm(chat, write, signal);
  approvals.decide(approvals.current()!.id, "allow-chat");
  expect(await inside).toBe(true);
  expect(await approvals.confirm(chat, write, signal)).toBe(true);
  const outside = approvals.confirm(chat, { ...write, arguments: { path: "/etc/hosts" }, sensitive: "outside-workspace" }, signal);
  expect(approvals.current()).toMatchObject({ tool: "write", sensitive: "outside-workspace" });
  expect(() => approvals.decide(approvals.current()!.id, "allow-chat")).toThrow("asked each time");
  approvals.decide(approvals.current()!.id, "deny");
  expect(await outside).toBe(false);
});

it("binds an Always allow grant to its account and revokes it at once when removed", async () => {
  const dir = await mkdtemp(join(tmpdir(), "approvals-account-"));
  try {
    const approvals = new ToolApprovals(() => {});
    await approvals.persistTo(join(dir, "grants.json"));
    const read = { provider: "github" as const, providerName: "GitHub", account: "ada", tool: "issue_read", arguments: {}, connectionId: "c1", configHash: "h1" };
    const first = approvals.confirm(chat, read, signal);
    approvals.decide(approvals.current()!.id, "allow-always");
    expect(await first).toBe(true);
    expect(await approvals.confirm(chat, read, signal)).toBe(true);
    // Another account of the same connector asks again.
    const other = approvals.confirm(chat, { ...read, account: "grace", connectionId: "c2" }, signal);
    expect(approvals.current()).toMatchObject({ account: "grace" });
    approvals.decide(approvals.current()!.id, "deny");
    expect(await other).toBe(false);
    // Removing the saved grant ends this session's permission too.
    await approvals.removeGrant(approvals.savedGrants()[0]!.id);
    const again = approvals.confirm(chat, read, signal);
    expect(approvals.current()).not.toBeNull();
    approvals.decide(approvals.current()!.id, "deny");
    expect(await again).toBe(false);
  } finally { await rm(dir, { recursive: true, force: true }); }
});
