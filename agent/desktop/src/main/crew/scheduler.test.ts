import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Conversation, CrewQueueItem } from "../../shared.js";
import { CrewRosterStore, defaultThreadLimit, type CrewHost } from "../crew.js";
import { CrewRuns, type CrewRunHost } from "./scheduler.js";

let root: string;
let conversations: Map<string, Conversation>;
/** Conversations with a run in progress, as the desktop service would report them. */
let working: Set<string>;
let started: { conversation: string; prompt: string; model: string }[];
let steered: { conversation: string; text: string }[];
let host: CrewHost;
let runHost: CrewRunHost & { stop: ReturnType<typeof vi.fn> };
let changes: CrewQueueItem[][];

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-runs-"));
  conversations = new Map(); working = new Set(); started = []; steered = []; changes = [];
  host = {
    store: {
      newConversation: async (_project, connectors = []) => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => conversations.get(id)!,
      save: async () => {},
      setConnectors: async (id, connectors) => ({ ...conversations.get(id)!, connectors }),
    },
    send: async (target, prompt, model) => {
      working.add(target);
      started.push({ conversation: target, prompt, model });
      const conversation = conversations.get(target)!;
      conversation.runs.push(randomUUID());
      return conversation;
    },
    deleteConversation: async (id) => { conversations.delete(id); },
    connectedAccounts: async () => [],
    confirm: async () => true,
  };
  runHost = {
    isWorking: (id) => working.has(id),
    stop: vi.fn(async (id: string) => { finish(id); }),
    steer: async (conversation, text) => { if (!working.has(conversation)) return false; steered.push({ conversation, text }); return true; },
    conversation: (id) => conversations.get(id)!,
    changed: (items) => changes.push(items),
    report: () => {},
  };
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

let runs: CrewRuns;
function finish(conversation: string) {
  working.delete(conversation);
  runs.ended(conversation);
}
const settle = () => new Promise((resolve) => setTimeout(resolve, 20));
const bot = (name: string) => ({ name, role: "", personality: "", model: "m", color: "green" as const });

async function setup() {
  const store = new CrewRosterStore(root, host);
  await store.load();
  runs = new CrewRuns(root, store, runHost);
  await runs.load();
  store.scheduler = runs;
  return store;
}

describe("Crew run scheduler", () => {
  it("defaults to a thread limit from memory, between 3 and 16", () => {
    expect(defaultThreadLimit(2 * 2 ** 30)).toBe(3);
    expect(defaultThreadLimit(16 * 2 ** 30)).toBe(8);
    expect(defaultThreadLimit(128 * 2 ** 30)).toBe(16);
  });

  it("runs two bots at once and queues a bot at its thread limit until a slot frees", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, { ...bot("Orin"), settings: { threadLimit: 1 } });
    const thread = await store.newThread(orin.id);
    await store.send({ kind: "bot", id: nova.id }, "one");
    await store.send({ kind: "bot", id: orin.id }, "two");
    await store.send(thread, "three");
    expect(started.map((run) => run.prompt)).toEqual(["one", "two"]);
    expect(runs.list()).toMatchObject([{ reason: "limit", prompt: "three", conversationId: thread.thread }]);
    finish(orin.conversationId);
    await settle();
    expect(started.map((run) => run.prompt)).toEqual(["one", "two", "three"]);
    expect(runs.list()).toEqual([]);
  });

  it("never overlaps turns of one conversation, and starts waiting messages together as one turn", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, bot("Nova"));
    await store.send({ kind: "bot", id: nova.id }, "first");
    await store.send({ kind: "bot", id: nova.id }, "second");
    await store.send({ kind: "bot", id: nova.id }, "third");
    expect(runs.list().map((item) => [item.reason, item.prompt])).toEqual([["busy", "second"], ["busy", "third"]]);
    expect(JSON.parse(await readFile(join(root, "queue.json"), "utf8"))).toHaveLength(2);
    finish(nova.conversationId);
    await settle();
    expect(started.map((run) => run.prompt)).toEqual(["first", "second\n\nthird"]);
  });

  it("holds a paused bot's messages and stops its work until it is resumed", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, bot("Nova"));
    await store.send({ kind: "bot", id: nova.id }, "working");
    await store.setFlags({ kind: "bot", id: nova.id }, { paused: true });
    expect(runHost.stop).toHaveBeenCalledWith(nova.conversationId);
    await store.send({ kind: "bot", id: nova.id }, "later");
    await settle();
    expect(runs.list()).toMatchObject([{ reason: "paused", prompt: "later" }]);
    expect(started).toHaveLength(1);
    await store.setFlags({ kind: "bot", id: nova.id }, { paused: false });
    await settle();
    expect(started.map((run) => run.prompt)).toEqual(["working", "later"]);
  });

  it("steers a waiting message into the running turn, cancels another, and keeps the queue across a restart", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, bot("Nova"));
    await store.send({ kind: "bot", id: nova.id }, "first");
    await store.send({ kind: "bot", id: nova.id }, "also this");
    await store.send({ kind: "bot", id: nova.id }, "and this");
    const [steer, cancel] = runs.list();
    await runs.steer(steer!.id);
    expect(steered).toEqual([{ conversation: nova.conversationId, text: "also this" }]);
    const reopened = new CrewRuns(root, store, runHost);
    await reopened.load();
    expect(reopened.list().map((item) => item.prompt)).toEqual(["and this"]);
    await runs.cancel(cancel!.id);
    expect(runs.list()).toEqual([]);
    expect(changes.at(-1)).toEqual([]);
  });

  it("holds an archived bot's waiting messages until it is restored, and refuses new ones", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, bot("Nova"));
    await store.setFlags({ kind: "bot", id: nova.id }, { paused: true });
    await store.send({ kind: "bot", id: nova.id }, "later");
    await store.archiveBot(nova.id, true);
    await settle();
    expect(runs.list()).toMatchObject([{ reason: "paused", prompt: "later" }]);
    await expect(store.send({ kind: "bot", id: nova.id }, "now")).rejects.toThrow(/archived/);
    await store.archiveBot(nova.id, false);
    await settle();
    expect(started).toEqual([]);
    await store.setFlags({ kind: "bot", id: nova.id }, { paused: false });
    await settle();
    expect(started.map((run) => run.prompt)).toEqual(["later"]);
  });

  it("steers into the running turn, restarts it with a message first in line, and starts a retried send once", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, bot("Nova"));
    const chat = { kind: "bot" as const, id: nova.id };
    await store.send(chat, "first", undefined, { sendId: "send-0001" });
    await store.send(chat, "first", undefined, { sendId: "send-0001" });
    expect(started).toHaveLength(1);
    await expect(store.send(chat, "other", undefined, { sendId: "send-0001" })).rejects.toThrow(/already belongs/);
    await store.send(chat, "look at the tests too", undefined, { mode: "steer" });
    expect(steered).toEqual([{ conversation: nova.conversationId, text: "look at the tests too" }]);
    await store.send(chat, "later", undefined, { mode: "queue" });
    await store.send(chat, "start over with this", undefined, { mode: "restart" });
    expect(runHost.stop).toHaveBeenCalledWith(nova.conversationId);
    await settle();
    // The restart message starts first, joined with what was already waiting for this conversation.
    expect(started.at(-1)!.prompt).toBe("start over with this\n\nlater");
  });

  it("lets the Chief of Staff hand work to every other active bot", async () => {
    const store = await setup();
    const chief = await store.saveBot(null, bot("Nova"));
    await store.saveBot(null, bot("Orin"));
    const wren = await store.saveBot(null, bot("Wren"));
    await store.setFlags({ kind: "bot", id: wren.id }, { paused: true });
    await store.setChief(chief.id);
    expect(store.plan({ kind: "bot", id: chief.id }, "plan the launch").teammates.map((entry) => entry.name)).toEqual(["Orin"]);
    expect(store.settings().chiefId).toBe(chief.id);
  });

  it("drops a removed bot's waiting messages", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, bot("Nova"));
    await store.send({ kind: "bot", id: nova.id }, "first");
    await store.send({ kind: "bot", id: nova.id }, "second");
    await store.removeBot(nova.id);
    await store.flushRemovals();
    expect(runs.list()).toEqual([]);
  });
});
