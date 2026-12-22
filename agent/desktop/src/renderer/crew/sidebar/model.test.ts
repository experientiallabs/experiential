import { describe, expect, it } from "vitest";
import type { Conversation, CrewBot, CrewChannel } from "../../../shared.js";
import type { CrewChatStatus } from "../shell.js";
import { channelMembers, dropEdge, dropMove, listedBots, positionAfter, rowLabelSuffix, rowLine, rowMeta, rowTone, searchRoster, stepMove, threadsOf } from "./model.js";

const idle: CrewChatStatus = { working: false, queued: false, awaitingApproval: false, unread: false, paused: false, archived: false, failed: false, step: null, waiting: 0, updatedAt: null };
const bot = (id: string, name: string, extra: Partial<CrewBot> = {}): CrewBot => ({
  id, name, role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, paused: false,
  archivedAt: null, conversationId: `${id}-main`, threads: [], createdAt: 0, extensions: {}, folders: [], threadMeta: {},
  settings: { reasoningEffort: null, fallbackModels: [], threadLimit: null, replyStyle: "default", approval: { level: "ask", allowlist: [] }, folder: { kind: "private" }, checkWork: { enabled: false, checker: "model", model: null }, keepWarm: "default" }, ...extra,
});
const conversation = (id: string, title: string, archived = false): Conversation => ({ id, title, workspace: "/w", updatedAt: 0, runs: [], ...(archived ? { archived } : {}) });

describe("rowLine", () => {
  it("puts approval first, then pause over work (Pausing while a turn finishes), then work, waiting and failed", () => {
    const all = { ...idle, awaitingApproval: true, working: true, step: "Running a command", queued: true, waiting: 2, paused: true, failed: true };
    expect(rowLine(all, "Researcher")).toBe("Waiting for approval");
    expect(rowLine({ ...all, awaitingApproval: false }, "Researcher")).toBe("Pausing");
    expect(rowLine({ ...all, awaitingApproval: false, paused: false }, "Researcher")).toBe("Running a command");
    expect(rowLine({ ...all, awaitingApproval: false, paused: false, step: null }, "Researcher")).toBe("Working");
    expect(rowLine({ ...all, awaitingApproval: false, paused: false, working: false }, "Researcher")).toBe("Queued");
    expect(rowLine({ ...idle, waiting: 3, paused: true }, "Researcher")).toBe("Paused");
    expect(rowLine({ ...idle, waiting: 3 }, "Researcher")).toBe("3 waiting");
    expect(rowLine({ ...idle, paused: true, failed: true }, "Researcher")).toBe("Paused");
    expect(rowLine({ ...idle, failed: true }, "Researcher")).toBe("Failed");
    expect(rowLine(idle, "Researcher")).toBe("Researcher");
    // Idle with a last line: the reply, or the person's own message.
    expect(rowLine({ ...idle, last: { from: "bot", text: "Hi there", at: 1, unread: false } }, "Researcher")).toBe("Hi there");
    expect(rowLine({ ...idle, last: { from: "you", text: "Draft it", at: 1, unread: false } }, "Researcher")).toBe("You: Draft it");
    expect(rowLine({ ...idle, working: true, last: { from: "bot", text: "Hi there", at: 1, unread: false } }, "Researcher")).toBe("Working");
  });
  it("names a row by its most pressing state", () => {
    expect(rowLabelSuffix({ ...idle, awaitingApproval: true, working: true })).toBe(", waiting for your approval");
    expect(rowLabelSuffix({ ...idle, working: true, unread: true })).toBe(", working");
    expect(rowLabelSuffix({ ...idle, unread: true })).toBe(", new reply");
    expect(rowLabelSuffix({ ...idle, working: true, paused: true })).toBe(", paused");
    expect(rowLabelSuffix({ ...idle, working: true, waiting: 1 })).toBe(", working, queued");
    expect(rowLabelSuffix({ ...idle, queued: true })).toBe(", queued");
    expect(rowLabelSuffix(idle)).toBe("");
  });
});

describe("rowMeta", () => {
  it("names a queue behind the work, else the last line's time", () => {
    expect(rowMeta({ ...idle, working: true, waiting: 2 })).toEqual({ text: "2 queued", queued: true });
    expect(rowMeta({ ...idle, working: true, queued: true })).toEqual({ text: "1 queued", queued: true });
    expect(rowMeta({ ...idle, last: { from: "bot", text: "x", at: 1_000_000 - 120_000, unread: false } }, 1_000_000)).toEqual({ text: "2m", queued: false });
    expect(rowMeta(idle)).toEqual({ text: "", queued: false });
  });
});

describe("rowTone", () => {
  it("reads queued (starts by itself) apart from paused (waits for the person)", () => {
    expect(rowTone({ ...idle, queued: true }, "Queued")).toBe("queued");
    expect(rowTone({ ...idle, waiting: 2, paused: true }, "Paused")).toBeUndefined();
    expect(rowTone({ ...idle, working: true, queued: true }, "Working · Queued")).toBeUndefined();
    expect(rowTone({ ...idle, awaitingApproval: true, queued: true }, "Waiting for approval")).toBe("approval");
  });
});

describe("threads and search", () => {
  const nova = bot("n", "Nova", { role: "Researcher", threads: ["t1", "t2", "t3"] });
  const orin = bot("o", "Orin", { role: "Engineer" });
  const channel: CrewChannel = { id: "c", name: "Launch team", leadId: "n", memberIds: ["n", "o"], instructions: "", folder: { kind: "private" }, responder: "lead", pinned: false, unread: false, conversationId: "c-main", createdAt: 0, extensions: {} };
  const conversations = [conversation("t1", "Pricing study"), conversation("t2", "Old notes", true), conversation("t3", ""), conversation("c-main", "Release plan")];

  it("lists the main conversation first and leaves archived threads out", () => {
    // A main conversation with no messages yet goes by the bot's name.
    expect(threadsOf(nova, conversations)).toEqual([{ id: "n-main", title: "Nova", main: true, updatedAt: 0 }, { id: "t1", title: "Pricing study", main: false, updatedAt: 0 }, { id: "t3", title: "New thread", main: false, updatedAt: 0 }]);
  });
  it("matches names, roles, channel and thread titles, ignoring case and accents", () => {
    const roster = { bots: [nova, orin], channels: [channel] };
    expect(searchRoster(roster, conversations, "  ")).toBeNull();
    const byRole = searchRoster(roster, conversations, "engi")!;
    expect([...byRole.bots]).toEqual(["o"]);
    expect(byRole.channels.size).toBe(0);
    const byThread = searchRoster(roster, conversations, "PRÍCING")!;
    expect([...byThread.bots]).toEqual(["n"]);
    expect([...byThread.threads.get("n")!]).toEqual(["t1"]);
    expect([...searchRoster(roster, conversations, "release")!.channels]).toEqual(["c"]);
    expect(searchRoster(roster, conversations, "old notes")!.bots.size).toBe(0);
  });
  it("splits archived and hidden bots out of the list, keeping the host order", () => {
    const list = listedBots([bot("a", "A", { pinned: true }), bot("b", "B", { hidden: true }), bot("c", "C", { archivedAt: 1 }), bot("d", "D")]);
    expect(list.visible.map((entry) => entry.id)).toEqual(["a", "d"]);
    expect(list.hidden.map((entry) => entry.id)).toEqual(["b"]);
    expect(list.archived.map((entry) => entry.id)).toEqual(["c"]);
  });
  it("names a channel by its lead, then its members", () => {
    expect(channelMembers(channel, [nova, orin])).toBe("Nova, Orin");
  });
});

describe("reordering", () => {
  const ids = ["a", "b", "c", "d"];
  it("moves one place with Alt+arrows and stops at the ends", () => {
    expect(stepMove("bot", ids, "b", -1)).toEqual({ kind: "bot", id: "b", target: "a", edge: "before" });
    expect(stepMove("bot", ids, "b", 1)).toEqual({ kind: "bot", id: "b", target: "c", edge: "after" });
    expect(stepMove("bot", ids, "a", -1)).toBeNull();
    expect(stepMove("bot", ids, "d", 1)).toBeNull();
    expect(stepMove("bot", ids, "x", 1)).toBeNull();
  });
  it("drops before or after by the half of the row under the pointer", () => {
    expect(dropEdge(100, 40, 110)).toBe("before");
    expect(dropEdge(100, 40, 130)).toBe("after");
  });
  it("ignores drops that would leave the row where it is", () => {
    expect(dropMove("bot", ids, "b", "b", "before")).toBeNull();
    expect(dropMove("bot", ids, "b", "c", "before")).toBeNull();
    expect(dropMove("bot", ids, "b", "a", "after")).toBeNull();
    expect(dropMove("bot", ids, "b", "d", "after")).toEqual({ kind: "bot", id: "b", target: "d", edge: "after" });
    expect(dropMove("bot", ids, "d", "a", "before")).toEqual({ kind: "bot", id: "d", target: "a", edge: "before" });
  });
  it("reports the position a moved row lands at", () => {
    expect(positionAfter(ids, { kind: "bot", id: "d", target: "a", edge: "before" })).toBe(1);
    expect(positionAfter(ids, { kind: "bot", id: "a", target: "c", edge: "after" })).toBe(3);
    expect(positionAfter(ids, { kind: "bot", id: "b", target: "c", edge: "after" })).toBe(3);
  });
});
