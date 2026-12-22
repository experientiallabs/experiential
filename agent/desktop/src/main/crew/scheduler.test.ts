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
function finish(conversation: string, status?: "complete" | "aborted") {
  working.delete(conversation);
  runs.ended(conversation, status);
}
/** Lets queued drains and saved writes finish (a few timer turns, so a loaded machine does not race them). */
const settle = async () => { for (let turn = 0; turn < 5; turn += 1) await new Promise((resolve) => setTimeout(resolve, 20)); };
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

  it("starts a person's waiting message before an automation's waiting for the same bot", async () => {
    const store = await setup();
    const orin = await store.saveBot(null, { ...bot("Orin"), settings: { threadLimit: 1 } });
    const second = await store.newThread(orin.id), third = await store.newThread(orin.id);
    await store.send({ kind: "bot", id: orin.id }, "working");
    await store.send(second, "from the schedule", undefined, { origin: "feature" });
    await store.send(third, "from the person");
    expect(runs.list().map((item) => [item.prompt, item.origin ?? "person"])).toEqual([["from the schedule", "feature"], ["from the person", "person"]]);
    finish(orin.conversationId);
    await settle();
    expect(started.map((run) => run.prompt)).toEqual(["working", "from the person"]);
    finish(third.thread!);
    await settle();
    expect(started.map((run) => run.prompt)).toEqual(["working", "from the person", "from the schedule"]);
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
    // The chat takes the joined messages once, to draw each as its own message.
    expect(runs.takeParts(nova.conversationId)).toEqual(["second", "third"]);
    expect(runs.takeParts(nova.conversationId)).toBeUndefined();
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
    // The last active bot cannot be archived: another one stays.
    await store.saveBot(null, bot("Orin"));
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

  it("keeps a capped message waiting with the reason cap, and starts it on wake once the cap lifts", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, bot("Nova"));
    let capped = true;
    store.hooks = { extend: async () => ({}), removed: async () => {}, capped: () => capped };
    await store.send({ kind: "bot", id: nova.id }, "over the cap");
    expect(runs.list()).toMatchObject([{ reason: "cap", prompt: "over the cap" }]);
    expect(started).toEqual([]);
    capped = false;
    runs.wake();
    await settle();
    expect(started.map((run) => run.prompt)).toEqual(["over the cap"]);
  });

  it("stops the queue when the person stops a turn, until the next send or Send next; its own stops do not", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, bot("Nova"));
    const chat = { kind: "bot" as const, id: nova.id };
    await store.send(chat, "first");
    await store.send(chat, "second", undefined, { mode: "queue" });
    finish(nova.conversationId, "aborted");
    await settle();
    expect(runs.list()).toMatchObject([{ reason: "stopped", prompt: "second" }]);
    expect(started).toHaveLength(1);
    // A restart keeps the queue stopped across reopening, then Send next lets it go.
    const reopened = new CrewRuns(root, store, runHost);
    await reopened.load();
    expect(reopened.list()).toMatchObject([{ reason: "stopped" }]);
    runs.resume(nova.conversationId);
    await settle();
    expect(started.map((run) => run.prompt)).toEqual(["first", "second"]);
    // The next send after a stop starts what waited first.
    await store.send(chat, "third", undefined, { mode: "queue" });
    finish(nova.conversationId, "aborted");
    await settle();
    expect(runs.list()).toMatchObject([{ reason: "stopped", prompt: "third" }]);
    await store.send(chat, "fourth", undefined, { mode: "queue" });
    await settle();
    expect(started.map((run) => run.prompt)).toEqual(["first", "second", "third"]);
    expect(runs.list()).toMatchObject([{ reason: "busy", prompt: "fourth" }]);
    // Pausing the bot stops its turn without stopping its queue.
    await store.setFlags(chat, { paused: true });
    await store.setFlags(chat, { paused: false });
    await settle();
    expect(started.at(-1)!.prompt).toBe("fourth");
  });

  it("tells the sender what happened, and delivers a waiting message's staged files only when it starts", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, bot("Nova"));
    const delivered: string[] = [];
    const discarded: string[] = [];
    runHost.deliver = async (_id, files) => { delivered.push(...files.map((file) => file.id)); return files.map((file) => `attachments/${file.name}`); };
    runHost.discard = (files) => { discarded.push(...files.map((file) => file.id)); };
    const chat = { kind: "bot" as const, id: nova.id };
    const heard: unknown[] = [];
    await store.send(chat, "first", undefined, { outcome: (result) => heard.push(result) });
    const file = { id: "11111111-1111-4111-8111-111111111111", name: "notes.txt", bytes: 3, mimeType: "text/plain" };
    await store.send(chat, "with a file", undefined, { mode: "queue", staged: [file], outcome: (result) => heard.push(result) });
    expect(heard).toMatchObject([{ delivered: "started" }, { delivered: "queued", id: runs.list()[0]!.id }]);
    expect(delivered).toEqual([]);
    finish(nova.conversationId);
    await settle();
    expect(delivered).toEqual([file.id]);
    expect(discarded).toEqual([file.id]);
    // A steered message's files go into the running turn, named in the text.
    await store.send(chat, "look at this", undefined, { mode: "steer", staged: [{ ...file, id: "22222222-2222-4222-8222-222222222222" }], outcome: (result) => heard.push(result) });
    expect(steered.at(-1)!.text).toBe("look at this\n\n(Attached files, in the working directory: attachments/notes.txt)");
    expect(heard.at(-1)).toEqual({ delivered: "steered" });
  });

  it("takes over another queue's messages, and counts a channel turn toward its member's thread limit", async () => {
    const store = await setup();
    const nova = await store.saveBot(null, { ...bot("Nova"), settings: { threadLimit: 1 } });
    const taken = await runs.adopt([{ id: randomUUID(), chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, botId: nova.id, prompt: "old", reason: "stopped", since: 1 },
      { id: "not-an-id", chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, botId: nova.id, prompt: "bad", reason: "busy", since: 1 }]);
    expect(taken).toBe(1);
    await settle();
    expect(runs.list()).toMatchObject([{ prompt: "old", reason: "stopped" }]);
    const room = randomUUID();
    expect(runs.atLimit(nova.id)).toBe(false);
    const release = runs.turnStarted(room, nova.id);
    expect(runs.atLimit(nova.id)).toBe(true);
    release();
    expect(runs.atLimit(nova.id)).toBe(false);
    runs.turnStarted(room, nova.id);
    runs.ended(room, "complete");
    expect(runs.atLimit(nova.id)).toBe(false);
  });
});
