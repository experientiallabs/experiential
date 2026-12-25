import { describe, expect, it } from "vitest";
import type { CrewBot, CrewChannel, CrewRoster, RunEvent, Turn } from "../../shared.js";
import { DEFAULT_ROOM_SETTINGS, MAX_GOAL_TURNS, type RoomSettings } from "../../crew-rooms.js";
import type { CrewTurnRequest } from "../crew-features/types.js";
import { RoomEngine, type RoomLog } from "./rooms.js";
import type { RouteVerdict } from "./routing.js";
import { botFields } from "../../crew-bot.fixture.js";

const id = (n: number) => `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
const bot = (n: number, name: string, role = ""): CrewBot => ({ id: id(n), name, role, personality: "", model: `model-${name.toLowerCase()}`, color: "green",
  avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, conversationId: id(100 + n), createdAt: 0, ...botFields(), extensions: {} });

/** A fake app: each started turn answers with the next scripted reply (or "ok"), right after it starts. */
function setup(responder: CrewChannel["responder"], settings: Partial<RoomSettings> = {}, route?: (message: string, budgetMs?: number) => RouteVerdict,
  script: { replies?: string[]; tools?: boolean[]; tokens?: number[]; busy?: () => boolean; turnLimit?: (conversationId: string) => number | undefined; fail?: string[]; steer?: (conversationId: string, text: string) => Promise<boolean> } = {}) {
  const ada = bot(1, "Ada", "Lead"), ben = bot(2, "Ben", "Writer"), cy = bot(3, "Cy", "Checker"), out = bot(4, "Kai");
  const channel: CrewChannel = { id: id(10), name: "Room", leadId: ada.id, memberIds: [ben.id, cy.id], instructions: "", folder: { kind: "private" },
    responder, pinned: false, unread: false, conversationId: id(20), createdAt: 0, ...botFields(), extensions: { rooms: { ...DEFAULT_ROOM_SETTINGS, ...settings } } };
  const roster: CrewRoster = { bots: [ada, ben, cy, out], channels: [channel] };
  const requests: CrewTurnRequest[] = [];
  const turns: Record<string, Turn[]> = {};
  const all = () => Object.values(turns).flat();
  let conversations = 0;
  const replies: string[] = [];
  const logs: Record<string, RoomLog> = {};
  let clock = 1000, runs = 0;
  const engine: RoomEngine = new RoomEngine({
    roster: () => roster,
    runTurn: async (request) => {
      requests.push(request);
      const runId = id(1000 + ++runs);
      const text = replies.shift() ?? "ok";
      const tool = script.tools?.shift() ?? false, tokens = script.tokens?.shift() ?? 1000;
      // A scripted failure: this turn ends with that error instead of a reply.
      const failure = roster.bots.find((entry) => entry.id === request.speakerId) && script.fail?.includes(request.speakerId) ? "400: The model rejected the request" : null;
      const events = [
        { seq: 1, ts: clock++, type: "run_start", runId, model: "m", prompt: request.prompt, attachments: [], restored: false },
        ...(tool ? [{ seq: 2, ts: clock++, type: "tool_start", id: "t", name: "bash", args: {} }] : []),
        { seq: 3, ts: clock++, type: "turn", model: "m", inputTokens: tokens, cachedInputTokens: 0, outputTokens: 1, costUsd: 0, durationMs: 1, stopReason: "stop" },
        ...(failure ? [{ seq: 4, ts: clock++, type: "error", message: failure }] : [{ seq: 4, ts: clock++, type: "text", delta: text }]),
        { seq: 5, ts: clock++, type: "run_end", status: failure ? "error" : "complete", turns: 1, costUsd: 0, durationMs: 1 },
      ] as RunEvent[];
      const conversationId = request.conversationId ?? channel.conversationId;
      (turns[conversationId] ??= []).push({ id: runId, index: turns[conversationId].length, events });
      setTimeout(() => engine.ended(runId, failure ? "error" : "complete"), 25);
      return { conversationId, runId };
    },
    history: async (conversationId) => turns[conversationId] ?? [],
    stop: async () => {},
    gateway: async () => ({ kind: "hosted" as const, baseUrl: "http://gateway/v1", apiKey: "key" }),
    routing: async () => ({ enabled: true, model: "experiential-small" }),
    departments: async () => [],
    saveSettings: async (_id, next) => { channel.extensions = { rooms: next }; },
    load: async (key) => logs[key] ?? null,
    save: async (key, next) => { logs[key] = structuredClone(next); },
    changed: () => {},
    report: (error) => { throw error; },
    route: async (request) => route ? route(request.message, request.budgetMs) : { kind: "fallback", reason: "error" },
    availability: () => script.busy?.() ? "busy" : "free",
    ...(script.turnLimit ? { turnLimit: script.turnLimit } : {}),
    ...(script.steer ? { steer: script.steer } : {}),
    title: async () => "Model title",
    threads: {
      load: async () => null, save: async () => {}, changed: () => {}, now: () => clock++,
      newConversation: async () => ({ id: id(5000 + ++conversations) }),
      forkConversation: async () => ({ id: id(5000 + ++conversations) }),
      deleteConversation: async () => {},
      history: async (conversationId) => turns[conversationId] ?? [],
    },
    now: () => clock++,
  });
  const idle = async () => { for (let i = 0; i < 2000; i += 1) { await new Promise((resolve) => setTimeout(resolve, 2)); const states = await Promise.all((await engine.threads.list(channel)).map((thread) => engine.state(channel.id, thread.conversationId)));
    if (!states.some((state) => state.working)) return; } throw new Error("still working"); };
  if (script.replies) replies.push(...script.replies);
  return { advance: (ms: number) => { clock += ms; }, logs, engine, channel, ada, ben, cy, out, requests, replies, idle, all, speakers: () => requests.map((request) => roster.bots.find((entry) => entry.id === request.speakerId)!.name) };
}

describe("channel rounds", () => {
  it("stops a turn at the conversation's own turn limit (the roster's one setting), not the channel's", async () => {
    const asked: string[] = [];
    // 0.0002 minutes is 12 ms, shorter than the fake turn (25 ms).
    const room = setup("lead", {}, undefined, { turnLimit: (conversationId) => { asked.push(conversationId); return 0.0002; } });
    await room.engine.post(room.channel, "hi");
    await room.idle();
    expect(asked).toContain(room.channel.conversationId);
    expect((await room.engine.state(room.channel.id)).rows.map((row) => row.kind)).toContain("timeout");
  });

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

  it("routing gets 4 s on a cold connection (the first call, or after five idle minutes) and 1.5 s when warm; a timeout marks the lead's reply", async () => {
    const budgets: (number | undefined)[] = [];
    const room = setup("auto", {}, (message, budgetMs) => { budgets.push(budgetMs); return message.includes("slow") ? { kind: "fallback", reason: "timeout" } : { kind: "member", botId: id(2), probability: 0.9 }; });
    await room.engine.post(room.channel, "first");
    await room.idle();
    await room.engine.post(room.channel, "second");
    await room.idle();
    room.advance(6 * 60_000);
    await room.engine.post(room.channel, "after a pause, slow");
    await room.idle();
    expect(budgets).toEqual([4000, 1500, 4000]);
    expect(room.speakers()).toEqual(["Ben", "Ben", "Ada"]);
    const runs = Object.values((await room.engine.state(room.channel.id)).runs);
    expect(runs[2]).toMatchObject({ botId: id(1), routingTimedOut: true });
    expect(runs[0]!.routingTimedOut).toBeUndefined();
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

  it("runs a thread in its own conversation, titles it, and closes it when a bot asks", async () => {
    const room = setup("mentioned");
    const thread = await room.engine.threads.create(room.channel);
    await room.engine.post(room.channel, "@Ben draft the launch email please", undefined, thread.conversationId);
    await room.idle();
    expect(room.requests[0]!.conversationId).toBe(thread.conversationId);
    const [, made] = await room.engine.threads.list(room.channel);
    expect(made).toMatchObject({ unread: true });
    await expect.poll(async () => (await room.engine.threads.list(room.channel))[1]!.title).toBe("Model title");
    expect((await room.engine.state(room.channel.id)).runs).toEqual({});
    // close_thread marks the close while the turn runs; the turn's end must see it.
    await room.engine.post(room.channel, "@Ben one more", undefined, thread.conversationId);
    await expect.poll(() => room.requests.length).toBe(2);
    await room.engine.threads.update(room.channel, thread.conversationId, (entry) => { entry.closing = id(2); });
    await room.idle();
    const closed = (await room.engine.threads.list(room.channel))[1]!;
    expect(closed.closing).toBeUndefined();
    expect(closed).toMatchObject({ closedBy: id(2) });
    expect(closed.closedAt).toBeTypeOf("number");
    expect((await room.engine.state(room.channel.id, thread.conversationId)).rows.map((row) => row.text)).toContain("Ben closed this thread.");
  });

  it("steers the member answering the person, refuses to steer handed work unless named, and sends a late steer as a new message", async () => {
    const steered: string[] = [];
    let accept = true;
    const room = setup("lead", {}, undefined, { steer: async (_conversation, text) => { if (!accept) return false; steered.push(text); return true; } });
    await room.engine.post(room.channel, "draft the plan");
    expect(await room.engine.post(room.channel, "make it shorter", undefined, undefined, true)).toBe("steered");
    expect(steered).toEqual(["make it shorter"]);
    expect((await room.engine.state(room.channel.id)).queue).toEqual([]);
    accept = false;
    expect(await room.engine.post(room.channel, "and add dates", undefined, undefined, true)).toBe(true);
    const state = await room.engine.state(room.channel.id);
    expect(state.rows.map((row) => row.text)).toContain("Ada had finished its turn, so this was sent as a new message.");
    expect(state.queue.map((entry) => entry.text)).toEqual(["and add dates"]);
    await room.idle();
  });

  it("does not steer a member doing handed work with an unnamed line", async () => {
    const steered: string[] = [];
    const room = setup("mentioned", {}, undefined, { steer: async (_conversation, text) => { steered.push(text); return true; } });
    // Ben runs because Ada named him (a mention, not the person's own message).
    await room.engine.post(room.channel, "@Ada ask @Ben");
    await expect.poll(() => room.requests.length).toBeGreaterThan(0);
    const engine = room.engine as unknown as { rooms: Map<string, { current?: { botId: string; runId?: string }; log: { runs: Record<string, { origin: string }> } }> };
    const live = [...engine.rooms.values()][0]!;
    live.current = { botId: room.ben.id, runId: "handed" };
    live.log.runs.handed = { origin: "mention" };
    expect(await room.engine.post(room.channel, "faster please", undefined, undefined, true)).toBe(true);
    expect(steered).toEqual([]);
    expect((await room.engine.state(room.channel.id)).rows.map((row) => row.text)).toContain("Ben is working on what a teammate handed it, so this was sent as a new message. Name @ben to steer it.");
    expect(await room.engine.post(room.channel, "@Ben faster please", undefined, undefined, true)).toBe("steered");
    expect(steered).toEqual(["@Ben faster please"]);
    await room.idle();
  });

  it("asks once for a short result when a turn worked but said nothing", async () => {
    const room = setup("mentioned", {}, undefined, { replies: ["", "Did it."], tools: [true, false] });
    await room.engine.post(room.channel, "@Ben fix it");
    await room.idle();
    expect(room.requests).toHaveLength(2);
    expect(room.requests[1]!.prompt).toContain("Reply now with one short message");
    expect((await room.engine.state(room.channel.id)).rows.map((row) => row.kind)).toEqual(["summary"]);
  });

  it("flags a large context once and can continue in a fresh thread", async () => {
    const room = setup("mentioned", {}, undefined, { tokens: [150_000, 160_000] });
    await room.engine.post(room.channel, "@Ben go");
    await room.idle();
    await room.engine.post(room.channel, "@Ben again");
    await room.idle();
    const state = await room.engine.state(room.channel.id);
    expect(state.context[id(2)]).toBe(160_000);
    expect(state.rows.filter((row) => row.kind === "context")).toHaveLength(1);
    const fresh = await room.engine.continueFresh(room.channel.id, room.channel.conversationId);
    expect((await room.engine.threads.list(room.channel)).find((entry) => entry.conversationId === fresh)!.seed).toContain("User: @Ben go");
  });

  it("waits for a member busy elsewhere before its turn", async () => {
    let busy = true;
    const room = setup("mentioned", {}, undefined, { busy: () => busy });
    await room.engine.post(room.channel, "@Ben go");
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(room.requests).toHaveLength(0);
    expect((await room.engine.state(room.channel.id)).busy.map((entry) => entry.botId)).toEqual([id(2)]);
    busy = false;
    await room.idle();
    expect(room.speakers()).toEqual(["Ben"]);
  }, 10_000);

  it("tells the bot that handed work over why it failed, in the lines its next turn reads", async () => {
    const room = setup("lead", {}, undefined, { fail: [id(2)] });
    await room.engine.wake(room.channel.id, [id(2)], id(1), "research pricing", room.channel.conversationId, { [id(2)]: "research pricing" });
    await room.idle();
    const rows = Object.values(room.logs).flatMap((log) => log.rows);
    expect(rows.find((row) => row.kind === "handoff_failed")?.text).toBe("Ben couldn't finish what Ada handed over: 400: The model rejected the request");
    await room.engine.post(room.channel, "how is it going?");
    await room.idle();
    expect(room.requests.at(-1)!.instructions).toContain("Ben couldn't finish what Ada handed over");
  });

  it("in a bot-to-bot channel the last speaker answers a plain message", async () => {
    const room = setup("mentioned", { dm: true });
    await room.engine.wake(room.channel.id, [id(2)], id(1), "hello Ben");
    await room.idle();
    await room.engine.post(room.channel, "what did you decide?");
    await room.idle();
    expect(room.speakers()).toEqual(["Ben", "Ben"]);
    await room.engine.post(room.channel, "/goal ship");
    await room.idle();
    expect(room.requests).toHaveLength(2);
  });
});
