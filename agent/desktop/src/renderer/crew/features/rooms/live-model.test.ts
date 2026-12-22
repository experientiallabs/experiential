import { describe, expect, it } from "vitest";
import type { Assignment } from "../../../../main/crew-features/assignments.js";
import type { CrewChannel, CrewRoster, ToolApproval, Turn } from "../../../../shared.js";
import { approvalsElsewhere, ENDED_LINE_MS, liveLine, sentTo } from "./live-model.js";

const record = (patch: Partial<Assignment>): Assignment => ({
  id: "a1", rootId: "r1", parentId: null, depth: 1, origin: "person", chat: { kind: "channel", id: "c1" }, conversationId: "conv", runId: "run", callId: "call", index: 0,
  requester: { botId: "nova", name: "Nova" }, assignee: { botId: "orin", name: "Orin", agent: "orin" }, task: "Research.", key: "research", status: "working",
  createdAt: 1000, startedAt: 1000, reported: false, events: [], ...patch,
});

describe("the team's live line", () => {
  it("shows who works for the latest request, then how it ended for a short while", () => {
    expect(liveLine([], 0)).toBeNull();
    expect(liveLine([record({})], 5000)).toEqual({ kind: "working", names: ["Orin"], lead: "Nova", since: 1000 });
    expect(liveLine([record({}), record({ id: "a2", status: "queued", assignee: { botId: "wren", name: "Wren", agent: "wren" } })], 5000)?.kind).toBe("working");
    expect(liveLine([record({ status: "waiting" })], 5000)?.kind).toBe("asking");
    const done = record({ status: "done", endedAt: 13_000 });
    expect(liveLine([done], 14_000)).toMatchObject({ kind: "answered", names: ["Orin"], seconds: 12 });
    expect(liveLine([done], 13_000 + ENDED_LINE_MS + 1)).toBeNull();
    expect(liveLine([record({ status: "failed", outcome: "expired", endedAt: 2000 })], 3000)?.kind).toBe("outOfTime");
    expect(liveLine([record({ status: "cancelled", outcome: "stopped", endedAt: 2000 })], 3000)?.kind).toBe("stopped");
    // An older request's open hand-off does not speak for the latest one.
    expect(liveLine([record({ status: "queued" }), record({ id: "a2", rootId: "r2", createdAt: 2000, status: "done", endedAt: 3000 })], 4000)?.kind).toBe("answered");
  });
});

const channel = (patch: Partial<CrewChannel>): CrewChannel => ({ id: "dm", name: "Nova, Orin", leadId: "nova", memberIds: ["orin"], instructions: "", folder: { kind: "private" }, responder: "mentioned",
  pinned: false, unread: false, conversationId: "dm-conv", createdAt: 0, extensions: { rooms: { dm: true } }, ...patch });
const roster = { bots: [{ id: "nova", name: "Nova" }, { id: "orin", name: "Orin" }], channels: [channel({}), channel({ id: "team", name: "Launch", conversationId: "team-conv", extensions: {} })] } as unknown as CrewRoster;
const turn = (name: string, args: Record<string, unknown>): Turn => ({ events: [{ type: "tool_start", id: "t1", name, args }] } as unknown as Turn);

describe("where a bot's words went", () => {
  it("finds the bot-to-bot channel or the posted channel, and an approval waiting there", () => {
    expect(sentTo(roster, "nova", { name: "talk_to_bot", args: { bot: "@orin" } })?.id).toBe("dm");
    expect(sentTo(roster, "nova", { name: "post_to_room", args: { room_id: "team" } })?.id).toBe("team");
    const review = { conversationId: "dm-conv" } as ToolApproval;
    expect(approvalsElsewhere([turn("talk_to_bot", { bot: "Orin" })], roster, "nova", [review], "nova-conv").map((entry) => entry.id)).toEqual(["dm"]);
    expect(approvalsElsewhere([turn("talk_to_bot", { bot: "Orin" })], roster, "nova", [], "nova-conv")).toEqual([]);
    expect(approvalsElsewhere([turn("talk_to_bot", { bot: "Orin" })], roster, "nova", [review], "dm-conv")).toEqual([]);
  });
});
