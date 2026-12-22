import { describe, expect, it } from "vitest";
import type { Conversation } from "../../../shared.js";
import { botThreads, filterThreads, mainThreadTitle, olderThan30Days, oneLine, queueActions, queueReasonText, rangeSelect, recentThreads, THIRTY_DAYS_MS, threadChat, threadLimitOf, unselectableReason } from "./model.js";

const conversation = (id: string, title: string, updatedAt: number, archived = false) =>
  ({ id, title, updatedAt, workspace: "/tmp", runs: [], ...(archived ? { archived } : {}) }) as Conversation;
const bot = { id: "b1", name: "Ada", conversationId: "main", threads: ["t1", "t2", "t3", "t4"] };
const conversations = [
  conversation("main", "Hello", 10), conversation("t1", "Research plan", 30), conversation("t2", "Old notes", 5, true),
  conversation("t3", "Inbox triage", 50), conversation("t4", "", 20),
];

describe("queue wording", () => {
  it("says why each message waits", () => {
    expect(queueReasonText({ reason: "paused" }, "Ada", 4)).toBe("Paused");
    expect(queueReasonText({ reason: "paused" }, "Ada", 4, true)).toBe("Archived");
    expect(queueReasonText({ reason: "busy" }, "Ada", 4)).toBe("Waiting for the current reply");
    expect(queueReasonText({ reason: "limit" }, "Ada", 4)).toBe("Waiting for a free slot (4 threads at once)");
    expect(queueReasonText({ reason: "limit" }, "Ada", 1)).toBe("Waiting for a free slot (1 thread at once)");
    expect(queueReasonText({ reason: "limit" }, "Ada", null)).toBe("Waiting for a free slot");
    expect(queueReasonText({ reason: "failed", problem: "The model is down." }, "Ada", 4)).toBe("Could not start: The model is down.");
    expect(queueReasonText({ reason: "failed" }, "Ada", 4)).toBe("Could not start: something went wrong");
  });
  it("offers Send now while busy or at the limit, Retry when it failed", () => {
    expect(queueActions({ reason: "busy" })).toEqual({ sendNow: true, retry: false });
    expect(queueActions({ reason: "limit" })).toEqual({ sendNow: true, retry: false });
    expect(queueActions({ reason: "paused" })).toEqual({ sendNow: false, retry: false });
    expect(queueActions({ reason: "failed" })).toEqual({ sendNow: false, retry: true });
  });
  it("puts a message on one short line", () => {
    expect(oneLine("  two\n lines  ")).toBe("two lines");
    expect(oneLine("abcdefghij", 5)).toBe("abcd…");
  });
  it("uses the bot's own thread limit before the app's", () => {
    expect(threadLimitOf({ settings: { threadLimit: 2 } } as never, 6)).toBe(2);
    expect(threadLimitOf({ settings: { threadLimit: null } } as never, 6)).toBe(6);
    expect(threadLimitOf(undefined, null)).toBeNull();
  });
});

describe("thread list", () => {
  it("puts the main thread first, then threads newest first, archived apart", () => {
    const { open, archived } = botThreads(bot, conversations);
    expect(open.map((row) => row.conversationId)).toEqual(["main", "t3", "t1", "t4"]);
    // The main conversation is named by what it is about (its first message), else by the bot.
    expect(open[0]).toMatchObject({ title: "Hello", main: true, chat: { kind: "bot", id: "b1" } });
    expect(mainThreadTitle(bot, { title: "New conversation" })).toBe("Ada");
    expect(mainThreadTitle(bot, undefined)).toBe("Ada");
    expect(open.find((row) => row.conversationId === "t4")?.title).toBe("New thread");
    expect(archived.map((row) => row.conversationId)).toEqual(["t2"]);
  });
  it("keeps a thread whose conversation has not loaded yet", () => {
    expect(botThreads({ ...bot, threads: ["gone"] }, conversations).open.map((row) => row.conversationId)).toEqual(["main", "gone"]);
  });
  it("opens the main conversation without a thread", () => {
    expect(threadChat(bot, "main")).toEqual({ kind: "bot", id: "b1" });
    expect(threadChat(bot, "t1")).toEqual({ kind: "bot", id: "b1", thread: "t1" });
  });
  it("filters by every word of the query", () => {
    const { open } = botThreads(bot, conversations);
    expect(filterThreads(open, "  ").length).toBe(4);
    expect(filterThreads(open, "PLAN res").map((row) => row.conversationId)).toEqual(["t1"]);
    expect(filterThreads(open, "hello").map((row) => row.conversationId)).toEqual(["main"]);
  });
  it("lists recent conversations that are not working", () => {
    const { open } = botThreads(bot, conversations);
    expect(recentThreads(open, (row) => row.conversationId === "t3", 2).map((row) => row.conversationId)).toEqual(["t1", "t4"]);
  });
});

describe("bulk selection", () => {
  const order = ["main", "a", "b", "c", "d"];
  const selectable = (id: string) => id !== "main" && id !== "c";
  it("says why main and running threads cannot be picked", () => {
    expect(unselectableReason({ main: true }, false)).toMatch(/main thread/);
    expect(unselectableReason({ main: false }, true)).toMatch(/Running/);
    expect(unselectableReason({ main: false }, false)).toBeNull();
  });
  it("selects a range from the anchor, skipping threads that cannot be picked", () => {
    expect([...rangeSelect(order, new Set(), "main", "d", selectable)].sort()).toEqual(["a", "b", "d"]);
    expect([...rangeSelect(order, new Set(["a", "b", "d"]), "d", "a", selectable)]).toEqual([]);
    expect([...rangeSelect(order, new Set(), null, "b", selectable)]).toEqual(["b"]);
    expect([...rangeSelect(order, new Set(), "gone", "b", selectable)]).toEqual(["b"]);
  });
  it("finds threads older than 30 days", () => {
    const now = 100 * THIRTY_DAYS_MS;
    expect(olderThan30Days({ updatedAt: now - THIRTY_DAYS_MS - 1 }, now)).toBe(true);
    expect(olderThan30Days({ updatedAt: now - 1 }, now)).toBe(false);
    expect(olderThan30Days({ updatedAt: 0 }, now)).toBe(false);
  });
});
