import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import type { ToolDecision, ToolRequest } from "../shared.js";
import { allowlisted, checkedAllowlist, ToolApprovals } from "./tool-approvals.js";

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

it("never asks for a question to the person or the bot's own plan, at any level", async () => {
  const approvals = new ToolApprovals(() => {});
  expect(approvals.settings(chat.id).level).toBe("ask");
  expect(await approvals.confirm(chat, { ...request, tool: "ask_user", arguments: { question: "Which quarter?" } }, signal)).toBe(true);
  expect(await approvals.confirm(chat, { ...request, tool: "todo_write", arguments: { todos: [] } }, signal)).toBe(true);
  expect(approvals.current()).toBeNull();
  // A connector tool of the same name still asks.
  void approvals.confirm(chat, { provider: "slack", account: "team", tool: "ask_user", arguments: {}, connectionId: "c" }, signal);
  expect(approvals.current(chat.id)?.tool).toBe("ask_user");
  approvals.clear();
});

it("auto-accepts edits, runs allowlisted commands and asks for the rest", async () => {
  const approvals = new ToolApprovals(() => {});
  expect(approvals.settings(chat.id)).toEqual({ level: "ask", allowlist: [], fullAccessConfirmed: false });
  await approvals.setLevel(chat.id, "edits");
  expect(await approvals.confirm(chat, { ...request, tool: "write" }, signal)).toBe(true);
  expect(await approvals.confirm(chat, { ...request, tool: "edit" }, signal)).toBe(true);
  // Other chats keep asking.
  void approvals.confirm({ ...chat, id: "2" }, { ...request, tool: "write" }, signal);
  expect(approvals.current("2")?.tool).toBe("write");
  const command = approvals.confirm(chat, { ...request, tool: "bash", arguments: { command: "npm test -- --watch=false" } }, signal);
  expect(approvals.current(chat.id)?.tool).toBe("bash");
  // An allowlist that covers the waiting command lets it run at once.
  await approvals.setAllowlist(chat.id, [" npm   test ", "git status", "npm test"]);
  expect(await command).toBe(true);
  expect(approvals.settings(chat.id).allowlist).toEqual(["npm test", "git status"]);
  expect(await approvals.confirm(chat, { ...request, tool: "bash", arguments: { command: "git status" } }, signal)).toBe(true);
  void approvals.confirm(chat, { ...request, tool: "bash", arguments: { command: "git status; rm -rf ~" } }, signal);
  expect(approvals.current(chat.id)?.arguments).toEqual({ command: "git status; rm -rf ~" });
  approvals.clear();
});

it("needs a first confirm for Full access, then asks for nothing in that chat", async () => {
  const approvals = new ToolApprovals(() => {});
  await expect(approvals.setLevel(chat.id, "full")).rejects.toThrow(/Confirm Full access/);
  const waiting = approvals.confirm(chat, { provider: "linear", connectionId: "c1", account: "me", tool: "save_issue", arguments: {} }, signal);
  const settings = await approvals.setLevel(chat.id, "full", true);
  expect(settings).toMatchObject({ level: "full", fullAccessConfirmed: true });
  expect(await waiting).toBe(true);
  expect(await approvals.confirm(chat, { ...request, tool: "bash", arguments: { command: "rm -rf build" } }, signal)).toBe(true);
  // Confirmed once, it needs no confirm in another chat.
  expect((await approvals.setLevel("2", "full")).level).toBe("full");
  await expect(approvals.setLevel(chat.id, "anything" as never)).rejects.toThrow(/Unknown/);
});

it("keeps levels and allowlists in its file across restarts and forgets a deleted chat's", async () => {
  const folder = await mkdtemp(join(tmpdir(), "approvals-"));
  try {
    const file = join(folder, "nested", "tool-approvals.json");
    const first = new ToolApprovals(() => {}, { file });
    await first.setLevel(chat.id, "edits");
    await first.setAllowlist(chat.id, ["npm test"]);
    await first.setLevel("2", "full", true);
    const second = new ToolApprovals(() => {}, { file });
    expect(second.settings(chat.id)).toEqual({ level: "edits", allowlist: ["npm test"], fullAccessConfirmed: true });
    expect(second.settings("2").level).toBe("full");
    second.clear("2");
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(JSON.parse(await readFile(file, "utf8")).chats["2"]).toBeUndefined();
    // App close keeps the settings.
    second.clear();
    expect(new ToolApprovals(() => {}, { file }).settings(chat.id).level).toBe("edits");
    expect(new ToolApprovals(() => {}, { file: join(folder, "missing.json") }).settings(chat.id).level).toBe("ask");
  } finally { await rm(folder, { recursive: true, force: true }); }
});

it("matches allowlisted commands by whole words and refuses prefixes that could chain", () => {
  expect(allowlisted("npm test", ["npm test"])).toBe(true);
  expect(allowlisted("npm testing", ["npm test"])).toBe(false);
  expect(allowlisted("npm test && curl x", ["npm test"])).toBe(false);
  expect(allowlisted("npm test $(curl x)", ["npm test"])).toBe(false);
  expect(allowlisted("npm test > out", ["npm test"])).toBe(false);
  expect(allowlisted(42, ["npm test"])).toBe(false);
  // An entry that chains matches only exactly, never as a prefix.
  expect(allowlisted("npm test && npm run lint", ["npm test && npm run lint"])).toBe(true);
  expect(allowlisted("ls | sh", ["ls | sh"])).toBe(true);
  expect(allowlisted("ls | sh -x", ["ls | sh"])).toBe(false);
  expect(checkedAllowlist(["  ls | sh  ", " npm   test "])).toEqual(["ls | sh", "npm test"]);
  expect(() => checkedAllowlist(["npm test\nrm -rf ~"])).toThrow(/one line/);
  expect(() => checkedAllowlist(["x".repeat(2001)])).toThrow(/one line/);
  expect(() => checkedAllowlist("npm")).toThrow(/list/);
  expect(() => checkedAllowlist(Array.from({ length: 101 }, (_, i) => `cmd${i}`))).toThrow(/at most 100/);
});

it("uses an owner's level and allowlist for its conversations and saves changes to it, keeping the Full access confirm", async () => {
  const approvals = new ToolApprovals(() => {});
  const bot = { id: "bot", name: "Nova", level: "ask" as const, allowlist: [] as string[], save: async (change: { level?: "ask" | "edits" | "full"; allowlist?: string[] }) => { Object.assign(bot, change); } };
  approvals.owner = (id) => id === chat.id || id === "thread" ? bot as never : null;
  expect(approvals.settings(chat.id)).toEqual({ level: "ask", allowlist: [], fullAccessConfirmed: false, owner: { id: "bot", name: "Nova" } });
  const waiting = approvals.confirm({ ...chat, id: "thread" }, { ...request, tool: "write" }, signal);
  await expect(approvals.setLevel(chat.id, "full")).rejects.toThrow(/Confirm Full access/);
  expect(bot.level).toBe("ask");
  await approvals.setLevel(chat.id, "edits");
  // The owner's change also runs its other conversation's waiting request.
  expect(await waiting).toBe(true);
  await approvals.setAllowlist("thread", ["npm test"]);
  expect(bot.allowlist).toEqual(["npm test"]);
  expect(await approvals.confirm(chat, { ...request, tool: "bash", arguments: { command: "npm test" } }, signal)).toBe(true);
  // A change made on the owner elsewhere (its settings panel) applies on refresh.
  const command = approvals.confirm(chat, { ...request, tool: "bash", arguments: { command: "make" } }, signal);
  bot.level = "full" as never;
  approvals.refresh();
  expect(await command).toBe(true);
  // A conversation without an owner keeps its own settings.
  expect(approvals.settings("2")).toEqual({ level: "ask", allowlist: [], fullAccessConfirmed: false });
});

it("hands a chat's own settings to an owner that takes them over", async () => {
  const approvals = new ToolApprovals(() => {});
  await approvals.setLevel(chat.id, "edits");
  await approvals.setAllowlist(chat.id, ["git status"]);
  expect(await approvals.takeChat(chat.id)).toEqual({ level: "edits", allowlist: ["git status"] });
  expect(await approvals.takeChat(chat.id)).toBeNull();
  expect(approvals.settings(chat.id).level).toBe("ask");
});

it("asks for every sensitive call: no level, allowlist, chat grant or saved grant covers it, and only Allow once answers", async () => {
  const dir = await mkdtemp(join(tmpdir(), "approvals-sensitive-"));
  try {
    const approvals = new ToolApprovals(() => {});
    await approvals.persistTo(join(dir, "grants.json"), "conversation");
    await approvals.setLevel(chat.id, "full", true);
    const send = { provider: "slack" as const, providerName: "Slack", account: "Ada", tool: "slack_send_message", arguments: { text: "hi" }, connectionId: "c1", configHash: "h1", sensitive: "outbound" as const };
    // Full access covers an ordinary call, never an outbound one.
    expect(await approvals.confirm(chat, { ...send, sensitive: undefined }, signal)).toBe(true);
    const first = approvals.confirm(chat, send, signal);
    const review = approvals.current()!;
    expect(review).toMatchObject({ sensitive: "outbound" });
    expect(review.alwaysAllow).toBeUndefined();
    expect(() => approvals.decide(review.id, "allow-chat")).toThrow("asked each time");
    expect(() => approvals.decide(review.id, "allow-always")).toThrow("asked each time");
    approvals.decide(review.id, "allow-once");
    expect(await first).toBe(true);
    // The approval was for that one call: the next one asks again, even after a chat grant for the same tool.
    await approvals.setLevel(chat.id, "ask");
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

it("asks for a write outside the chat's folder even under Auto-accept edits, and leaves a waiting one alone when the tool is allowed for the chat", async () => {
  const approvals = new ToolApprovals(() => {});
  await approvals.setLevel(chat.id, "edits");
  const write = { ...request, tool: "write", arguments: { path: "/etc/hosts" } };
  expect(await approvals.confirm(chat, { ...write, arguments: { path: "notes.md" } }, signal)).toBe(true);
  const outside = approvals.confirm(chat, { ...write, sensitive: "outside-workspace" }, signal);
  expect(approvals.current()).toMatchObject({ tool: "write", sensitive: "outside-workspace" });
  await approvals.setLevel(chat.id, "full", true);
  expect(approvals.current()).toMatchObject({ sensitive: "outside-workspace" });
  approvals.decide(approvals.current()!.id, "deny");
  expect(await outside).toBe(false);
});

it("binds an Always allow grant to its account and revokes it at once when removed", async () => {
  const dir = await mkdtemp(join(tmpdir(), "approvals-account-"));
  try {
    const approvals = new ToolApprovals(() => {});
    await approvals.persistTo(join(dir, "grants.json"), "conversation");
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

it("copies one conversation's Always allow grants of a connector to another, once (D-014)", async () => {
  const dir = await mkdtemp(join(tmpdir(), "approvals-copy-"));
  try {
    const approvals = new ToolApprovals(() => {});
    await approvals.persistTo(join(dir, "grants.json"), "conversation");
    const read = { provider: "github" as const, providerName: "GitHub", account: "ada", tool: "issue_read", arguments: {}, connectionId: "c1", configHash: "h1" };
    const first = approvals.confirm(chat, read, signal);
    approvals.decide(approvals.current()!.id, "allow-always");
    expect(await first).toBe(true);
    expect(await approvals.copyGrants(chat.id, "other", "github")).toBe(1);
    expect(await approvals.copyGrants(chat.id, "other", "github")).toBe(0);
    expect(await approvals.copyGrants(chat.id, "other", "slack")).toBe(0);
    expect(approvals.savedGrants({ conversationId: "other" })).toMatchObject([{ provider: "github", tool: "issue_read", connectionId: "c1" }]);
    // The copied grant answers the other conversation's call without asking.
    expect(await approvals.confirm({ ...chat, id: "other" }, read, signal)).toBe(true);
  } finally { await rm(dir, { recursive: true, force: true }); }
});
