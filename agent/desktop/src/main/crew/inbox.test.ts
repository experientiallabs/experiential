import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { CrewChat, CrewInboxItem, RunEvent } from "../../shared.js";
import type { RunEventBody } from "../../../../src/runner/protocol.js";
import { CrewInbox, MAX_INBOX, firstLine, type CrewInboxHost } from "./inbox.js";

const BOT = "11111111-1111-4111-8111-111111111111";
const LEAD = "22222222-2222-4222-8222-222222222222";
const CHANNEL = "33333333-3333-4333-8333-333333333333";
const BOT_CONV = "44444444-4444-4444-8444-444444444444";
const CHANNEL_CONV = "55555555-5555-4555-8555-555555555555";

let root: string;
let changes: CrewInboxItem[][];
let host: CrewInboxHost;
let inbox: CrewInbox;
let seq = 0;
const ev = (body: RunEventBody, ts = 1000 + seq): RunEvent => ({ seq: seq++, ts, ...body }) as RunEvent;
const end = (status: "complete" | "error" | "aborted", ts?: number) => ev({ type: "run_end", status, turns: 1, costUsd: 0, durationMs: 1 }, ts);

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-inbox-"));
  changes = [];
  const chats: Record<string, CrewChat> = { [BOT_CONV]: { kind: "bot", id: BOT }, [CHANNEL_CONV]: { kind: "channel", id: CHANNEL } };
  host = { chatFor: (id) => chats[id] ?? null, speakerOf: () => LEAD, changed: (items) => changes.push(items) };
  inbox = new CrewInbox(root, host);
  await inbox.load();
});
afterEach(async () => { await inbox.flush(); await rm(root, { recursive: true, force: true }); });

describe("CrewInbox", () => {
  it("posts a question as asked, with its options, once", async () => {
    const question = ev({ type: "question", id: "q1", question: "Which plan?\nMore detail.", options: ["A", "B"] });
    inbox.events(BOT_CONV, "run-1", [question]);
    inbox.events(BOT_CONV, "run-1", [question]);
    const [item] = inbox.list();
    expect(inbox.list()).toHaveLength(1);
    expect(item).toMatchObject({ kind: "asked", headline: "Which plan?", options: ["A", "B"], botId: BOT, read: false, done: false });
    await inbox.flush();
    const saved = JSON.parse(await readFile(join(root, "inbox.json"), "utf8"));
    expect(saved.items).toHaveLength(1);
    expect((await stat(join(root, "inbox.json"))).mode & 0o777).toBe(0o600);
  });

  it("posts a failed turn with its error text", () => {
    inbox.events(BOT_CONV, "run-1", [ev({ type: "error", message: "Model unavailable" }), end("error")]);
    expect(inbox.list()[0]).toMatchObject({ kind: "failed", headline: "Model unavailable", text: "Model unavailable" });
  });

  it("posts the last answer's first line when a bot chat finishes, across batches", () => {
    inbox.events(BOT_CONV, "run-1", [ev({ type: "text", delta: "Looking." }), ev({ type: "tool_start", id: "t", name: "bash", args: {} })]);
    inbox.events(BOT_CONV, "run-1", [ev({ type: "tool_end", id: "t", name: "bash", isError: false, output: "", durationMs: 1 }), ev({ type: "text", delta: "## Done" }), ev({ type: "text", delta: " now\nDetails" })]);
    inbox.events(BOT_CONV, "run-1", [end("complete")]);
    expect(inbox.list()[0]).toMatchObject({ kind: "finished", headline: "Done now" });
  });

  it("keeps one finished item per conversation, the newer one", () => {
    inbox.events(BOT_CONV, "run-1", [ev({ type: "text", delta: "First" }), end("complete")]);
    inbox.events(BOT_CONV, "run-2", [ev({ type: "text", delta: "Second" }), end("complete")]);
    expect(inbox.list().map((item) => item.headline)).toEqual(["Second"]);
  });

  it("posts no finished item for a channel, but its speaker on a question", () => {
    inbox.events(CHANNEL_CONV, "run-1", [ev({ type: "text", delta: "Answer" }), end("complete")]);
    expect(inbox.list()).toEqual([]);
    inbox.events(CHANNEL_CONV, "run-2", [ev({ type: "question", id: "q", question: "Go?", options: [] })]);
    expect(inbox.list()[0]).toMatchObject({ botId: LEAD, chat: { kind: "channel", id: CHANNEL } });
  });

  it("ignores aborted runs and conversations that are not Crew's", () => {
    inbox.events(BOT_CONV, "run-1", [ev({ type: "text", delta: "x" }), end("aborted")]);
    inbox.events("66666666-6666-4666-8666-666666666666", "run-1", [ev({ type: "question", id: "q", question: "?", options: [] })]);
    expect(inbox.list()).toEqual([]);
  });

  it("settles open questions when a new run starts in their conversation", () => {
    inbox.events(BOT_CONV, "run-1", [ev({ type: "question", id: "q", question: "Go?", options: [] })]);
    inbox.started(CHANNEL_CONV);
    expect(inbox.list()[0]?.done).toBe(false);
    inbox.started(BOT_CONV);
    expect(inbox.list()[0]).toMatchObject({ done: true, read: true });
  });

  it("posts messages, marks read, all read and done", () => {
    const a = inbox.post({ chat: { kind: "bot", id: BOT }, conversationId: BOT_CONV, botId: BOT, headline: "Report ready", text: "Report ready\nSee it." });
    const b = inbox.post({ chat: { kind: "bot", id: BOT }, conversationId: BOT_CONV, botId: BOT, headline: "Another" });
    expect(a).toMatchObject({ kind: "messaged", headline: "Report ready", text: "Report ready\nSee it." });
    inbox.read(a.id, true);
    expect(inbox.list().find((item) => item.id === a.id)!.read).toBe(true);
    inbox.read(a.id, false);
    expect(inbox.list().find((item) => item.id === a.id)!.read).toBe(false);
    inbox.readAll();
    expect(inbox.list().every((item) => item.read)).toBe(true);
    inbox.done(b.id);
    expect(inbox.list().find((item) => item.id === b.id)!.done).toBe(true);
    expect(changes.length).toBeGreaterThanOrEqual(5);
  });

  it("forgets a conversation's or a bot's items", () => {
    inbox.post({ chat: { kind: "bot", id: BOT }, conversationId: BOT_CONV, botId: BOT, headline: "One" });
    inbox.events(CHANNEL_CONV, "run-1", [ev({ type: "question", id: "q", question: "Go?", options: [] })]);
    inbox.forget({ conversationId: BOT_CONV });
    expect(inbox.list().map((item) => item.conversationId)).toEqual([CHANNEL_CONV]);
    inbox.forget({ botId: LEAD });
    expect(inbox.list()).toEqual([]);
  });

  it("keeps at most MAX_INBOX items, dropping the oldest, and reloads them", async () => {
    for (let index = 0; index < MAX_INBOX + 3; index += 1) inbox.post({ chat: { kind: "bot", id: BOT }, conversationId: BOT_CONV, botId: BOT, headline: `m${index}` });
    expect(inbox.list()).toHaveLength(MAX_INBOX);
    await inbox.flush();
    const again = new CrewInbox(root, host);
    await again.load();
    expect(again.list()).toHaveLength(MAX_INBOX);
    expect(again.list().some((item) => item.headline === "m0")).toBe(false);
  });

  it("remembers posted events across a restart, and survives a damaged file", async () => {
    const question = ev({ type: "question", id: "q", question: "Go?", options: [] });
    inbox.events(BOT_CONV, "run-1", [question]);
    inbox.done(inbox.list()[0]!.id);
    await inbox.flush();
    const again = new CrewInbox(root, host);
    await again.load();
    again.events(BOT_CONV, "run-1", [question]);
    expect(again.list()).toHaveLength(1);
    await writeFile(join(root, "inbox.json"), "{oops");
    const damaged = new CrewInbox(root, host);
    await damaged.load();
    expect(damaged.list()).toEqual([]);
  });

  it("reads a first line without Markdown marks", () => {
    expect(firstLine("\n\n- **Bold** item\nnext")).toBe("Bold item");
    expect(firstLine("   ")).toBe("");
  });
});
