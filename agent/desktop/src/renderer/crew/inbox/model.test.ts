import { describe, expect, it } from "vitest";
import type { CrewBot, CrewInboxItem, CrewRoster } from "../../../shared.js";
import { answerText, approvalItems, chatOfConversation, conversationRows, countLabel, filterRows, groupItems, headlineCopy, matchesSearch, nextAfter, reasonWord, waitingItems } from "./model.js";

const item = (patch: Partial<CrewInboxItem>): CrewInboxItem => ({
  id: "i", kind: "asked", chat: { kind: "bot", id: "b1" }, conversationId: "c1", botId: "b1", headline: "Which plan?", text: "Which plan?", at: 1, read: false, done: false, ...patch,
});
const bot = (patch: Partial<CrewBot>): CrewBot => ({
  id: "b1", name: "Ada", role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false,
  paused: false, archivedAt: null, conversationId: "c1", threads: ["t1"], folders: [], threadMeta: {}, settings: {} as CrewBot["settings"], createdAt: 1, extensions: {}, ...patch,
});
const roster: CrewRoster = {
  bots: [bot({}), bot({ id: "b2", name: "Gone", conversationId: "c2", threads: [], archivedAt: 5 })],
  channels: [{ id: "ch", name: "ops", leadId: "b1", memberIds: [], instructions: "", folder: { kind: "private" }, responder: "lead", pinned: true, unread: false, conversationId: "c3", createdAt: 2, extensions: {} }],
};

describe("inbox model", () => {
  it("words a headline by what waits", () => {
    expect(headlineCopy(1, 0).title).toBe("1 thing needs you");
    expect(headlineCopy(3, 1).title).toBe("3 things need you");
    expect(headlineCopy(0, 2)).toEqual({ title: "2 unread", hint: "Nothing needs an answer." });
    expect(headlineCopy(0, 0)).toEqual({ title: "All clear", hint: "Nothing is waiting for you right now." });
  });

  it("counts only open items that need the user", () => {
    const items = [item({ id: "a" }), item({ id: "b", kind: "finished" }), item({ id: "c", done: true }), item({ id: "d", kind: "failed" })];
    expect(waitingItems(items).map((entry) => entry.id)).toEqual(["a", "d"]);
    expect(countLabel(12)).toBe("9+");
    expect(reasonWord("approval")).toBe("Needs your OK");
  });

  it("groups newest first, done apart", () => {
    const groups = groupItems([item({ id: "a", at: 1 }), item({ id: "b", at: 2 }), item({ id: "f", kind: "finished" }), item({ id: "d", done: true })]);
    expect(groups.forYou.map((entry) => entry.id)).toEqual(["b", "a"]);
    expect(groups.activity.map((entry) => entry.id)).toEqual(["f"]);
    expect(groups.done.map((entry) => entry.id)).toEqual(["d"]);
  });

  it("matches every word across sender, conversation, headline, text and choices", () => {
    const entry = item({ options: ["Ship it"] });
    expect(matchesSearch(entry, "ada ship", { sender: "Ada", conversation: "Launch" })).toBe(true);
    expect(matchesSearch(entry, "launch plan", { sender: "Ada", conversation: "Launch" })).toBe(true);
    expect(matchesSearch(entry, "ada nope", { sender: "Ada", conversation: "Launch" })).toBe(false);
    expect(matchesSearch(entry, "  ", { sender: "", conversation: "" })).toBe(true);
  });

  it("advances to the next item, else the previous, else the list", () => {
    expect(nextAfter(["a", "b", "c"], "b")).toBe("c");
    expect(nextAfter(["a", "b", "c"], "c")).toBe("b");
    expect(nextAfter(["a"], "a")).toBeNull();
  });

  it("joins the chosen option and the note", () => {
    expect(answerText("Plan B", " Soon ")).toBe("Plan B\n\nSoon");
    expect(answerText(null, "Only a note")).toBe("Only a note");
    expect(answerText(null, " ")).toBe("");
  });

  it("finds a conversation's chat and turns reviews into approval items", () => {
    expect(chatOfConversation(roster, "t1")).toEqual({ kind: "bot", id: "b1", thread: "t1" });
    expect(chatOfConversation(roster, "c3")).toEqual({ kind: "channel", id: "ch" });
    expect(chatOfConversation(roster, "zz")).toBeNull();
    const items = approvalItems([
      { id: "r1", conversationId: "c3", conversationTitle: "ops", provider: "local", account: "", tool: "bash", arguments: { command: "ls" } },
      { id: "r2", conversationId: "zz", conversationTitle: "", provider: "local", account: "", tool: "x", arguments: {} },
    ], roster, 42);
    expect(items).toHaveLength(1);
    expect(items[0]).toMatchObject({ id: "approval:r1", kind: "approval", reviewId: "r1", botId: "b1", headline: "Wants to run a command", at: 42 });
  });

  it("lists open conversations and filters them", () => {
    const rows = conversationRows(roster, [{ id: "t1", title: "Research", workspace: "", updatedAt: 10, runs: [] }], (chat) => chat.thread ? "working" : "read");
    expect(rows.map((row) => row.title)).toEqual(["Research", "#ops", "Ada"]);
    expect(filterRows(rows, "all", "working").map((row) => row.conversationId)).toEqual(["t1"]);
    expect(filterRows(rows, "channel:ch", "any")).toHaveLength(1);
    expect(filterRows(rows, "bot:b1", "waiting")).toEqual([]);
  });
});
