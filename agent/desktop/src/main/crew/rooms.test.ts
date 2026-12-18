import { describe, expect, it } from "vitest";
import type { CrewBot, CrewChannel, CrewRoster, RunEvent, Turn } from "../../shared.js";
import { DEFAULT_ROOM_SETTINGS, MAX_GOAL_TURNS, type RoomSettings } from "../../crew-rooms.js";
import type { CrewTurnRequest } from "../crew-features/types.js";
import { RoomEngine, type RoomLog } from "./rooms.js";
import type { RouteVerdict } from "./routing.js";

const id = (n: number) => `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
const bot = (n: number, name: string, role = ""): CrewBot => ({ id: id(n), name, role, personality: "", model: `model-${name.toLowerCase()}`, color: "green",
  avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, conversationId: id(100 + n), createdAt: 0, extensions: {} });

/** A fake app: each started turn answers with the next scripted reply (or "ok"), right after it starts. */
function setup(responder: CrewChannel["responder"], settings: Partial<RoomSettings> = {}, route?: (message: string) => RouteVerdict) {
  const ada = bot(1, "Ada", "Lead"), ben = bot(2, "Ben", "Writer"), cy = bot(3, "Cy", "Checker"), out = bot(4, "Kai");
  const channel: CrewChannel = { id: id(10), name: "Room", leadId: ada.id, memberIds: [ben.id, cy.id], instructions: "", folder: { kind: "private" },
    responder, pinned: false, unread: false, conversationId: id(20), createdAt: 0, extensions: { rooms: { ...DEFAULT_ROOM_SETTINGS, ...settings } } };
  const roster: CrewRoster = { bots: [ada, ben, cy, out], channels: [channel] };
  const requests: CrewTurnRequest[] = [];
  const turns: Turn[] = [];
  const replies: string[] = [];
  let log: RoomLog | null = null;
  let clock = 1000, runs = 0;
  const engine: RoomEngine = new RoomEngine({
    roster: () => roster,
    runTurn: async (request) => {
      requests.push(request);
      const runId = id(1000 + ++runs);
      const text = replies.shift() ?? "ok";
      const events: RunEvent[] = [
        { seq: 1, ts: clock++, type: "run_start", runId, model: "m", prompt: request.prompt, attachments: [], restored: false },
        { seq: 2, ts: clock++, type: "text", delta: text },
        { seq: 3, ts: clock++, type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 1 },
      ] as RunEvent[];
      turns.push({ id: runId, index: turns.length, events });
      setTimeout(() => engine.ended(runId, "complete"), 25);
      return { conversationId: channel.conversationId, runId };
    },
    history: async () => turns,
    stop: async () => {},
    gateway: async () => ({ baseUrl: "http://gateway/v1", apiKey: "key" }),
    routing: async () => ({ enabled: true, model: "experiential-small" }),
    departments: async () => [],
    saveSettings: async (_id, next) => { channel.extensions = { rooms: next }; },
    load: async () => log,
    save: async (_id, next) => { log = structuredClone(next); },
    changed: () => {},
    report: (error) => { throw error; },
    route: async (request) => route ? route(request.message) : { kind: "fallback", reason: "error" },
    now: () => clock++,
  });
  const idle = async () => { for (let i = 0; i < 2000; i += 1) { await new Promise((resolve) => setTimeout(resolve, 2)); if (!(await engine.state(channel.id)).working) return; } throw new Error("still working"); };
  return { engine, channel, ada, ben, cy, out, requests, replies, idle, speakers: () => requests.map((request) => roster.bots.find((entry) => entry.id === request.speakerId)!.name) };
}

describe("channel rounds", () => {
  it("on Only who I @mention, a plain message wakes nobody and @Ben runs only Ben", async () => {
    const room = setup("mentioned");
    await room.engine.post(room.channel, "hi");
    await room.idle();
    expect(room.requests).toEqual([]);
    expect((await room.engine.state(room.channel.id)).rows.map((row) => row.kind)).toEqual(["message"]);
    await room.engine.post(room.channel, "@Ben do X");
    await room.idle();
    expect(room.speakers()).toEqual(["Ben"]);
    expect(room.requests[0]!.prompt).toBe("@Ben do X");
    expect(room.requests[0]!.delegate).toBe(false);
  });

  it("on Pick automatically, a confident pick answers and a weak one falls back to the lead", async () => {
    const room = setup("auto", {}, (message) => message.includes("draft") ? { kind: "member", botId: id(2), probability: 0.9 } : { kind: "fallback", reason: "low_confidence", probability: 0.4 });
    await room.engine.post(room.channel, "write a draft");
    await room.idle();
    await room.engine.post(room.channel, "anything else?");
    await room.idle();
    expect(room.speakers()).toEqual(["Ben", "Ada"]);
    const state = await room.engine.state(room.channel.id);
    expect(Object.values(state.runs)[0]!.routed).toEqual({ probability: 0.9 });
  });

  it("follows a reply's mention, stops after six hops, and @everyone does not wake who already spoke", async () => {
    const room = setup("lead");
    room.replies.push("@Cy please check");
    await room.engine.post(room.channel, "start");
    await room.idle();
    expect(room.speakers()).toEqual(["Ada", "Cy"]);
    const meta = Object.values((await room.engine.state(room.channel.id)).runs);
    expect(meta[1]).toMatchObject({ origin: "mention", fromId: id(1), hop: 1 });

    const ping = setup("lead");
    ping.replies.push("@Ben", "@Cy", "@Ben", "@Cy", "@Ben", "@Cy", "@Ben", "@Cy");
    await ping.engine.post(ping.channel, "go");
    await ping.idle();
    expect(ping.speakers()).toEqual(["Ada", "Ben", "Cy", "Ben", "Cy", "Ben", "Cy"]);
    expect((await ping.engine.state(ping.channel.id)).rows.at(-1)!.kind).toBe("limit");

    const all = setup("everyone");
    all.replies.push("done", "@everyone thoughts?", "fine");
    await all.engine.post(all.channel, "go");
    await all.idle();
    expect(all.speakers()).toEqual(["Ada", "Ben", "Cy"]);
  });

  it("with two turns per member, each answers twice in order and the last turn says to wrap up", async () => {
    const room = setup("everyone", { turns: 2 });
    await room.engine.post(room.channel, "plan it");
    await room.idle();
    expect(room.speakers()).toEqual(["Ada", "Ben", "Cy", "Ada", "Ben", "Cy"]);
    expect(room.requests[0]!.instructions).toContain("turn 1 of 2");
    expect(room.requests[3]!.instructions).toContain("This is your final turn in this exchange (turn 2 of 2)");
    expect(room.requests[1]!.prompt).toContain("It's your turn");
  });

  it("queues messages sent while it works, joins those within two minutes, and runs them as one turn", async () => {
    const room = setup("lead");
    await room.engine.post(room.channel, "first");
    await room.engine.post(room.channel, "second");
    await room.engine.post(room.channel, "third");
    const state = await room.engine.state(room.channel.id);
    expect(state.queue).toHaveLength(1);
    expect(state.queue[0]).toMatchObject({ text: "second\n\nthird", count: 2 });
    await room.idle();
    expect(room.requests.map((request) => request.prompt)).toEqual(["first", "second\n\nthird"]);
  });

  it("holds a member named with a stop word and skips it until resumed", async () => {
    const room = setup("everyone");
    await room.engine.post(room.channel, "@Ben stop");
    expect((await room.engine.state(room.channel.id)).settings.holds).toEqual([id(2)]);
    await room.engine.post(room.channel, "go");
    await room.idle();
    expect(room.speakers()).toEqual(["Ada", "Cy"]);
    await room.engine.post(room.channel, "@Ben resume");
    expect((await room.engine.state(room.channel.id)).settings.holds).toEqual([]);
  });

  it("refuses a mention of a bot outside the channel with a row, and treats (pass) as no reply", async () => {
    const room = setup("mentioned");
    room.replies.push("(pass)");
    await room.engine.post(room.channel, "@Kai and @Cy look");
    await room.idle();
    expect(room.speakers()).toEqual(["Cy"]);
    const kinds = (await room.engine.state(room.channel.id)).rows.map((row) => row.kind);
    expect(kinds).toContain("outsider");
    expect(kinds).toContain("passed");
  });

  it("runs Finish together until the 13-turn limit when the coordinator keeps going", async () => {
    const room = setup("lead");
    for (let turn = 1; turn <= MAX_GOAL_TURNS; turn += 1) {
      room.replies.push(turn % 2 ? `Next. <crew-goal>{"status":"continue","next":"${turn % 4 === 1 ? "Ben" : "Cy"}","instruction":"step ${turn}"}</crew-goal>` : `did step ${turn - 1}`);
    }
    await room.engine.post(room.channel, "/goal ship the launch");
    await room.idle();
    expect(room.requests).toHaveLength(MAX_GOAL_TURNS);
    expect(room.speakers().slice(0, 3)).toEqual(["Ada", "Ben", "Ada"]);
    expect(room.requests[0]!.prompt).toBe("ship the launch");
    expect(room.requests[0]!.instructions).toContain("turn 1 of at most 13");
    expect(room.requests[1]!.prompt).toBe("step 1");
    const state = await room.engine.state(room.channel.id);
    expect(state.goals[0]).toMatchObject({ status: "limit-reached", turn: 13 });
    expect(state.rows.at(-1)!.text).toContain("13-turn safety limit");
  });

  it("ends a goal run when the coordinator says it is completed", async () => {
    const room = setup("lead");
    room.replies.push(`Plan. <crew-goal>{"status":"continue","next":"cy","instruction":"check it"}</crew-goal>`, "checked", `All set. <crew-goal>{"status":"completed","detail":"Shipped"}</crew-goal>`);
    await room.engine.post(room.channel, "/goal ship");
    await room.idle();
    expect(room.speakers()).toEqual(["Ada", "Cy", "Ada"]);
    expect((await room.engine.state(room.channel.id)).goals[0]).toMatchObject({ status: "completed", detail: "Shipped" });
  });
});
