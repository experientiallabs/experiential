import { randomUUID } from "node:crypto";
import { appendFile, copyFile, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { activePath } from "../../crew-chat-branches.js";
import type { ConversationMeta, ConversationQueue, SendResult } from "../../crew-chat-types.js";
import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { Conversation, CrewChat, RunEvent, Turn } from "../../shared.js";
import type { CrewFeatureContext } from "../crew-features/types.js";
import type { RunListener } from "../service.js";
import { conversationActions, type ChatActionsDeps } from "./conversation-actions.js";
import { BRANCH_MARKER, sessionLeaf, sessionPath } from "./chat/session-file.js";
import { unusedContext } from "../crew-features/context.fixture.js";

let root: string;
let conversations: Map<string, Conversation>;
let turns: Map<string, Turn[]>;
let working: Map<string, string>;
let listeners: RunListener[];
let steerResult: boolean;
let entry: number;
let service: { steer: ReturnType<typeof vi.fn>; stop: ReturnType<typeof vi.fn>; changeConversation: ReturnType<typeof vi.fn> } & Record<string, unknown>;
let crew: { send: ReturnType<typeof vi.fn> } & Record<string, unknown>;
let ctx: CrewFeatureContext;
let call: (name: string, ...args: unknown[]) => Promise<unknown>;

const BOT: string = randomUUID();
const CONV: string = randomUUID();
const chat: CrewChat = { kind: "bot", id: BOT };
const directory = (id: string) => join(root, "conversations", id);

/** What the runner does: continue the session file from its leaf, then report the run started. */
async function simulateStart(id: string, prompt: string): Promise<Conversation> {
  const dir = directory(id);
  await mkdir(dir, { recursive: true });
  const leaf = await sessionLeaf(dir).catch(() => null);
  if (leaf === null && !(await readFile(sessionPath(dir), "utf8").catch(() => ""))) {
    await writeFile(sessionPath(dir), `${JSON.stringify({ type: "session", version: 3, id: "s", timestamp: "t", cwd: dir })}\n`);
  }
  entry += 1;
  const u = `u${entry}`, a = `a${entry}`;
  await appendFile(sessionPath(dir), `${JSON.stringify({ type: "message", id: u, parentId: leaf })}\n${JSON.stringify({ type: "message", id: a, parentId: u })}\n`);
  const runId = randomUUID();
  const conversation = conversations.get(id)!;
  conversation.runs.push(runId);
  const events = [{ seq: 0, ts: 1, type: "run_start", runId, model: "m", prompt, attachments: [], restored: false }, { seq: 1, ts: 2, type: "text", delta: `reply to ${prompt}` }] as RunEvent[];
  turns.set(id, [...turns.get(id) ?? [], { id: runId, index: conversation.runs.length - 1, events }]);
  working.set(id, runId);
  for (const listener of listeners) listener.started?.({ conversationId: id, runId });
  return structuredClone(conversation);
}
function endRun(id: string, status: RunEndStatus = "complete"): void {
  const runId = working.get(id)!;
  working.delete(id);
  for (const listener of listeners) listener.ended?.({ conversationId: id, runId, status });
}
const meta = () => call("meta", CONV) as Promise<ConversationMeta>;
const queue = () => call("queue", CONV) as Promise<ConversationQueue>;
const saved = async () => JSON.parse(await readFile(join(root, "chat", "conversations", `meta-${CONV}.json`), "utf8")) as { meta: ConversationMeta; session: Record<string, { base?: string | null; leaf?: string | null }> };
/** Sends and lets the run finish, waiting until its leaf is recorded. */
async function exchange(text: string): Promise<string> {
  const result = await call("send", chat, text) as SendResult & { runId: string };
  endRun(CONV);
  await vi.waitFor(async () => expect((await saved()).session[result.runId]?.leaf).toBeTruthy());
  return result.runId;
}
const lastLine = async (id = CONV) => JSON.parse((await readFile(sessionPath(directory(id)), "utf8")).trim().split("\n").at(-1)!) as Record<string, unknown>;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-actions-"));
  conversations = new Map([[CONV, { id: CONV, title: "Nova", workspace: join(root, "ws"), updatedAt: 0, runs: [], temporary: true }]]);
  turns = new Map(); working = new Map(); listeners = []; steerResult = true; entry = 0;
  await mkdir(join(root, "ws"), { recursive: true });
  await mkdir(join(root, "chat"), { recursive: true });
  service = {
    steer: vi.fn(async () => steerResult),
    stop: vi.fn(async (id: string) => { setTimeout(() => endRun(id, "aborted"), 5); }),
    isWorking: (id: string) => working.has(id),
    activeState: () => [...working].map(([conversationId, runId]) => ({ conversationId, runId })),
    listen: (listener: RunListener) => { listeners.push(listener); },
    gatewayConnection: vi.fn(),
    changeConversation: vi.fn(async (id: string, change: string) => {
      if (change === "delete") { conversations.delete(id); return; }
      const fork: Conversation = { ...structuredClone(conversations.get(id)!), id: randomUUID(), forkedFrom: { id, runCount: conversations.get(id)!.runs.length } };
      conversations.set(fork.id, fork);
      turns.set(fork.id, structuredClone(turns.get(id) ?? []));
      await mkdir(directory(fork.id), { recursive: true });
      await copyFile(sessionPath(directory(id)), sessionPath(directory(fork.id)));
      return fork;
    }),
    store: {
      get: (id: string) => { const value = conversations.get(id); if (!value) throw new Error("gone"); return value; },
      directory,
      history: async (id: string) => structuredClone(turns.get(id) ?? []),
      workingDirectory: async () => join(root, "ws"),
    },
  };
  crew = {
    roster: () => ({ bots: [{ id: BOT, name: "Nova", model: "m", conversationId: CONV }], channels: [] }),
    send: vi.fn(async (_chat: CrewChat, text: string, _skill: unknown, options: { conversationId?: string }) => simulateStart(options.conversationId ?? CONV, text)),
    chatFor: (id: string) => (id === CONV ? chat : null),
  };
  const feature = conversationActions({
    service, crew, root: join(root, "chat"), savePath: async () => null, openPaths: async () => [],
    openExternal: async () => {}, openSettings: () => {}, workingDirectory: async () => join(root, "ws"), saveCopyPath: async () => null,
  } as unknown as ChatActionsDeps);
  ctx = {
    ...unusedContext(),
    id: "chat", dataDir: join(root, "chat"), readJson: async (_f, fallback) => fallback, writeJson: async () => {},
    roster: crew.roster as CrewFeatureContext["roster"], chatFor: crew.chatFor as CrewFeatureContext["chatFor"],
    setExtension: async () => {}, emit: vi.fn(), send: vi.fn(),
  };
  await feature.onReady!(ctx);
  call = async (name, ...args) => feature.handlers![name]!(ctx, ...args);
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

describe("send", () => {
  it("starts a run when the bot is idle", async () => {
    const result = await call("send", chat, " hello ") as SendResult;
    expect(result).toEqual({ delivered: "started", conversationId: CONV, runId: conversations.get(CONV)!.runs[0] });
    expect(crew.send).toHaveBeenCalledWith(chat, "hello", undefined, {});
    await expect(call("send", chat, "   ")).rejects.toThrow(/Write a message first/);
  });

  it("steers a running turn, and queues when the steer does not land", async () => {
    await call("send", chat, "first");
    expect(await call("send", chat, "also this")).toEqual({ delivered: "steered", conversationId: CONV });
    expect(service.steer).toHaveBeenCalledWith(CONV, "also this");
    steerResult = false;
    const queued = await call("send", chat, "later", { mode: "auto" }) as SendResult;
    expect(queued).toMatchObject({ delivered: "queued", conversationId: CONV });
    expect((await queue()).items.map((item) => item.text)).toEqual(["later"]);
  });

  it("queues in queue mode and runs the next message when the turn ends", async () => {
    await call("send", chat, "first");
    await call("send", chat, "second", { mode: "queue" });
    await call("send", chat, "third", { mode: "queue" });
    expect(service.steer).not.toHaveBeenCalled();
    endRun(CONV);
    await vi.waitFor(() => expect(crew.send).toHaveBeenCalledTimes(2));
    expect(crew.send.mock.calls[1]![1]).toBe("second");
    expect((await queue()).items.map((item) => item.text)).toEqual(["third"]);
    endRun(CONV);
    await vi.waitFor(() => expect(crew.send).toHaveBeenCalledTimes(3));
    expect(await queue()).toEqual({ items: [], paused: false });
  });

  it("pauses the queue when the user stops the bot, and resumes it on request", async () => {
    await call("send", chat, "first");
    await call("send", chat, "second", { mode: "queue" });
    endRun(CONV, "aborted");
    await vi.waitFor(async () => expect((await queue()).paused).toBe(true));
    expect(crew.send).toHaveBeenCalledTimes(1);
    expect(await call("resumeQueue", CONV)).toEqual({ items: [], paused: false });
    expect(crew.send).toHaveBeenCalledTimes(2);
    expect(crew.send.mock.calls[1]![1]).toBe("second");
  });

  it("restarts: stops the turn, waits for it to end, then starts", async () => {
    await call("send", chat, "first");
    const result = await call("send", chat, "instead", { mode: "restart" }) as SendResult;
    expect(service.stop).toHaveBeenCalledWith(CONV);
    expect(result).toMatchObject({ delivered: "started" });
    expect(crew.send.mock.calls.map((args) => args[1])).toEqual(["first", "instead"]);
  });
});

describe("queue actions", () => {
  beforeEach(async () => {
    await call("send", chat, "first");
    await call("send", chat, "a", { mode: "queue" });
    await call("send", chat, "b", { mode: "queue" });
  });
  const ids = async () => (await queue()).items.map((item) => item.id);

  it("removes a queued message", async () => {
    const [first] = await ids();
    expect((await call("removeQueued", CONV, first) as ConversationQueue).items.map((item) => item.text)).toEqual(["b"]);
  });

  it("moves a queued message into the running turn", async () => {
    const [, second] = await ids();
    expect((await call("steerQueued", CONV, second) as ConversationQueue).items.map((item) => item.text)).toEqual(["a"]);
    expect(service.steer).toHaveBeenCalledWith(CONV, "b");
    steerResult = false;
    const [first] = await ids();
    await expect(call("steerQueued", CONV, first)).rejects.toThrow(/finished its turn/);
    expect((await queue()).items).toHaveLength(1);
    await expect(call("steerQueued", CONV, "missing")).rejects.toThrow(/already left the queue/);
  });
});

describe("branches", () => {
  it("records each run's parent, leaf and base as runs start and end", async () => {
    const one = await exchange("one");
    const two = await exchange("two");
    const record = await saved();
    expect(record.meta.links).toEqual({ [one]: { parent: null }, [two]: { parent: one } });
    expect(record.meta.active).toBe(two);
    expect(record.session).toEqual({ [one]: { base: null, leaf: "a1" }, [two]: { base: "a1", leaf: "a2" } });
  });

  it("edits a message as a new branch from the recorded base, only when idle", async () => {
    const one = await exchange("one");
    const two = await exchange("two");
    await call("send", chat, "busy");
    await expect(call("edit", chat, two, "two, better")).rejects.toThrow(/Wait for the bot/);
    endRun(CONV);
    await vi.waitFor(async () => expect(Object.keys((await saved()).session)).toHaveLength(3));
    const result = await call("edit", chat, two, "two, better") as SendResult & { runId: string };
    // The runner continues from a marker under run one's last entry.
    const marker = JSON.parse((await readFile(sessionPath(directory(CONV)), "utf8")).trim().split("\n").at(-3)!) as Record<string, unknown>;
    expect(marker).toMatchObject({ customType: BRANCH_MARKER, parentId: "a1" });
    const current = await meta();
    expect(current.links[result.runId]).toEqual({ parent: one, kind: "edit" });
    expect(activePath(conversations.get(CONV)!.runs, current)).toEqual([one, result.runId]);
    expect((await saved()).session[result.runId]?.base).toBe("a1");
  });

  it("regenerates a reply as a sibling version", async () => {
    const one = await exchange("one");
    const two = await exchange("two");
    const result = await call("regenerate", chat, two) as SendResult & { runId: string };
    expect(crew.send.mock.calls.at(-1)![1]).toBe("two");
    expect((await meta()).links[result.runId]).toEqual({ parent: one, kind: "regenerate" });
  });

  it("switches back to an older version and continues the model from its leaf", async () => {
    const one = await exchange("one");
    const two = await exchange("two");
    const edited = await call("edit", chat, two, "edited") as SendResult & { runId: string };
    endRun(CONV);
    await vi.waitFor(async () => expect((await saved()).session[edited.runId]?.leaf).toBeTruthy());
    await expect(call("switchBranch", CONV, randomUUID())).rejects.toThrow(/no longer in the conversation/);
    const switched = await call("switchBranch", CONV, two) as ConversationMeta;
    expect(switched.active).toBe(two);
    expect(await lastLine()).toMatchObject({ customType: BRANCH_MARKER, parentId: "a2" });
    expect(activePath(conversations.get(CONV)!.runs, await meta())).toEqual([one, two]);
    // The next message continues the shown branch.
    const next = await exchange("three");
    expect((await meta()).links[next]).toEqual({ parent: two });
  });

  it("starts the next run fresh", async () => {
    const one = await exchange("one");
    const fresh = await call("startFresh", CONV) as ConversationMeta;
    const marker = await lastLine();
    expect(marker).toMatchObject({ customType: BRANCH_MARKER, parentId: null });
    expect(fresh.next).toEqual({ fresh: true, base: marker.id });
    const two = await exchange("two");
    const record = await saved();
    expect(record.meta.links[two]).toEqual({ parent: one, fresh: true });
    expect(record.session[two]?.base).toBe(marker.id);
    expect(record.meta.next).toBeNull();
  });
});

describe("reactions, pins and forks", () => {
  it("toggles a reaction and refuses unknown ones", async () => {
    const run = await exchange("one");
    expect((await call("react", CONV, `${run}:bot`, "love") as ConversationMeta).reactions).toEqual({ [`${run}:bot`]: ["love"] });
    expect((await call("react", CONV, `${run}:bot`, "funny") as ConversationMeta).reactions).toEqual({ [`${run}:bot`]: ["love", "funny"] });
    await call("react", CONV, `${run}:bot`, "love");
    expect((await call("react", CONV, `${run}:bot`, "funny") as ConversationMeta).reactions).toEqual({});
    await expect(call("react", CONV, `${run}:bot`, "fire")).rejects.toThrow(/Unknown reaction/);
    await expect(call("react", CONV, "nope:bot", "love")).rejects.toThrow(/Unknown message/);
  });

  it("pins and unpins a message", async () => {
    const run = await exchange("one");
    expect((await call("pin", CONV, { runId: run, side: "user" }) as ConversationMeta).pinned).toEqual({ runId: run, side: "user" });
    expect((await call("pin", CONV, { runId: run, side: "other" }) as ConversationMeta).pinned).toEqual({ runId: run, side: "bot" });
    expect((await call("pin", CONV, null) as ConversationMeta).pinned).toBeNull();
  });

  it("forks from a reply and records the fork, but not a side question", async () => {
    const one = await exchange("one");
    await exchange("two");
    const fork = await call("fork", chat, one) as { conversationId: string; title: string };
    expect(fork.title).toBe("one");
    expect(await lastLine(fork.conversationId)).toMatchObject({ customType: BRANCH_MARKER, parentId: "a1" });
    expect((await meta()).forks).toEqual({ [`${one}:bot`]: [fork] });
    const forkMeta = await call("meta", fork.conversationId) as ConversationMeta;
    expect(forkMeta.active).toBe(one);
    const side = await call("fork", chat, one, { side: true }) as { conversationId: string };
    expect((await meta()).forks[`${one}:bot`]).toEqual([fork]);
    expect(side.conversationId).not.toBe(fork.conversationId);
  });

  it("keeps and discards only this chat's forks", async () => {
    const one = await exchange("one");
    const side = await call("fork", chat, one, { side: true }) as { conversationId: string };
    const stranger: string = randomUUID();
    conversations.set(stranger, { id: stranger, title: "x", workspace: root, updatedAt: 0, runs: [] });
    await expect(call("keepFork", chat, one, stranger, "x")).rejects.toThrow(/not a fork of this chat/);
    await expect(call("discardFork", chat, stranger)).rejects.toThrow(/not a fork of this chat/);
    const kept = await call("keepFork", chat, one, side.conversationId, "  Side  ") as ConversationMeta;
    expect(kept.forks).toEqual({ [`${one}:bot`]: [{ conversationId: side.conversationId, title: "Side" }] });
    await call("discardFork", chat, side.conversationId);
    expect(service.changeConversation).toHaveBeenLastCalledWith(side.conversationId, "delete");
    expect((await meta()).forks).toEqual({});
  });
});
