import { describe, expect, it } from "vitest";
import type { CrewBot, CrewChannel } from "../../../../shared.js";
import type { RoomState } from "../../../../crew-rooms.js";
import { channelMembers, faces, passed, placeholder, relayed, relayLine, responderSummary, visibleText } from "./model.js";
import { channelTargets } from "./composer.js";
import { mentionMatches } from "../../../../crew-mentions.js";
import { botFields } from "../../../../crew-bot.fixture.js";

const bot = (id: string, name: string): CrewBot => ({ id, name, role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, conversationId: id, createdAt: 0, ...botFields(), extensions: {} });
const [a, b, c, d] = [bot("a", "Nova"), bot("b", "Orin"), bot("c", "Wren"), bot("d", "Pax")];
const channel: CrewChannel = { id: "ch", name: "Launch", leadId: "a", memberIds: ["b", "c", "d"], instructions: "", folder: { kind: "private" }, responder: "lead", pinned: false, unread: false, conversationId: "x", createdAt: 0, ...botFields(), extensions: {} };
const room = (patch: Partial<RoomState>): RoomState => ({ channelId: "ch", conversationId: "x", context: {}, busy: [], settings: { turns: 1, timeoutMinutes: 20, holds: [] }, working: false, waiting: [], queue: [], rows: [], runs: {}, goals: [], ...patch });

describe("room faces", () => {
  it("puts the answering member first, then the queue, then held members", () => {
    const list = faces(channelMembers(channel, [d, c, b, a]), room({ current: "c", waiting: ["d"], settings: { turns: 1, timeoutMinutes: 20, holds: ["a"] } }));
    expect(list.map((face) => face.bot.name)).toEqual(["Wren", "Pax", "Nova", "Orin"]);
    expect(list.map((face) => face.title)).toEqual(["Wren: working…", "Pax: queued, 1 of 1", "Nova: held (stopped by you)", "Orin"]);
  });
  it("keeps the lead first without a room state", () => {
    expect(faces(channelMembers(channel, [d, c, b, a]), null).map((face) => face.bot.id)).toEqual(["a", "b", "c", "d"]);
    expect(faces(channelMembers(channel, [d, c, b, a]), null, new Set(["b"])).find((face) => face.bot.id === "b")).toMatchObject({ state: "elsewhere", title: "Orin is working in another chat" });
  });
});

describe("composer", () => {
  it("says who responds by mode", () => {
    expect(placeholder(channel, a)).toBe("Nova responds · @ to choose someone else");
    expect(placeholder({ ...channel, responder: "mentioned" }, a)).toBe("@ to bring a bot in");
    expect(placeholder({ ...channel, responder: "everyone" }, a)).toContain("everyone");
    expect(placeholder({ ...channel, responder: "auto" }, a)).toContain("picks");
  });
  it("offers members, everyone and departments with members here", () => {
    const targets = channelTargets(channel, [a, b, c, d], [{ id: "x", name: "Research", botIds: ["b", "zz"] }, { id: "y", name: "Empty", botIds: ["zz"] }]);
    expect(targets.map((target) => target.name)).toEqual(["Nova", "Orin", "Wren", "Pax", "everyone", "Research"]);
    expect(mentionMatches(targets, "re").map((target) => target.name)).toEqual(["Research", "Wren"]);
  });
});

describe("turn decorations", () => {
  it("hides prompts no person typed and names who woke whom", () => {
    expect(relayed({ origin: "user", botId: "a" })).toBe(false);
    expect(relayed({ origin: "mention", botId: "c", fromId: "a", hop: 1 })).toBe(true);
    const name = (id: string | undefined) => ({ a: "Nova", c: "Wren" } as Record<string, string>)[id ?? ""] ?? "?";
    expect(relayLine({ origin: "mention", botId: "c", fromId: "a", hop: 1 }, name)).toBe("Nova asked Wren");
    expect(relayLine({ origin: "round", botId: "c", turn: 2, of: 2 }, name)).toBe("Wren · turn 2 of 2, final");
    expect(relayLine({ origin: "goal", botId: "c", fromId: "a" }, name)).toBe("Goal step · Nova → Wren");
  });
  it("hides the goal block and a pass", () => {
    expect(visibleText('Next step.\n<crew-goal>{"status":"continue"}</crew-goal>')).toBe("Next step.");
    expect(visibleText("(pass)")).toBe("");
    expect(passed(" (Pass) ")).toBe(true);
    expect(passed("I pass on this")).toBe(false);
  });
});

describe("bot-to-bot channels and threads", () => {
  it("words a dm channel's placeholder and names threads", async () => {
    const { threadName, tokensLabel, isDm } = await import("./model.js");
    const dm = { ...channel, extensions: { rooms: { dm: true } } };
    expect(isDm(dm)).toBe(true);
    expect(placeholder(dm, a)).toBe("Reply here to continue the bot-to-bot conversation");
    expect(threadName({ title: "", main: true })).toBe("Main");
    expect(threadName({ title: "", firstLine: "x".repeat(60) })).toHaveLength(48);
    expect(threadName({ title: " Launch " })).toBe("Launch");
    expect(tokensLabel(124_400)).toBe("124k");
  });
});

describe("responder summary", () => {
  it("names the lead when the lead answers, else the mode", () => {
    expect(responderSummary(channel, [a, b])).toBe("Lead: Nova");
    expect(responderSummary({ ...channel, responder: "everyone" }, [a, b])).not.toMatch(/Nova|^Set$/);
  });
});
