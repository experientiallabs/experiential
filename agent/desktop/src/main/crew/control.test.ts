import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { connect } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ActiveRun, Conversation, Turn } from "../../shared.js";
import { CrewRosterStore, type CrewHost } from "../crew.js";
import { CrewFeatureHost } from "../crew-features/host.js";
import type { CrewAppServices } from "../crew-features/services.js";
import { closeShareControl, share } from "../crew-features/share.js";
import type { RunListener } from "../service.js";
import { BACKUP_NAME } from "./backups.js";
import { SERVE_KEY_ENV } from "./control-host.js";
import { ControlTokenStore, PairingThrottle, pairingQuestion } from "./pairing.js";

let root: string;
let conversations: Map<string, Conversation>;
let histories: Map<string, Turn[]>;
let active: ActiveRun[];
let listeners: RunListener[];
let handlers: Map<string, (...args: unknown[]) => unknown>;
let store: CrewRosterStore;
let answers: boolean[];
let asked: { message: string; detail: string }[];

async function start(options: { headless?: boolean } = {}) {
  const host: CrewHost = {
    store: {
      newConversation: async () => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], temporary: true };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => { const found = conversations.get(id); if (!found) throw new Error("Unknown conversation or turn."); return found; },
      save: async () => {},
      setConnectors: async (id) => conversations.get(id)!,
    },
    send: vi.fn(async (target: string) => {
      const conversation = conversations.get(target)!;
      const runId = randomUUID();
      conversation.runs.push(runId);
      active.push({ conversationId: target, runId });
      for (const listener of listeners) listener.started?.({ conversationId: target, runId });
      return conversation;
    }),
    deleteConversation: async (id) => { conversations.delete(id); },
    connectedAccounts: async () => [],
    confirm: async () => true,
  };
  store = new CrewRosterStore(join(root, "crew"), host);
  await store.load();
  const services = {
    version: "9.9.9", roster: store, conversation: (id: string) => host.store.get(id),
    skills: { list: async () => [], read: async () => { throw new Error("none"); }, add: async () => {}, remove: async () => {} },
    connectors: async () => [], models: async () => [{ id: "experiential-large" }, { id: "experiential-small" }],
    history: async (id: string) => histories.get(id) ?? [], activeRuns: () => active, approvals: () => [],
    stop: async (id: string) => { active = active.filter((run) => run.conversationId !== id); },
    listen: (listener: RunListener) => { listeners.push(listener); },
    dialogs: { open: async () => null, save: async () => null },
    headless: options.headless === true,
    ask: async (question: { message: string; detail: string }) => { asked.push(question); return answers.shift() ?? false; },
    reloadRoster: () => store.load(),
  } as unknown as CrewAppServices;
  await new CrewFeatureHost([share], { root: join(root, "crew"), roster: store, listen: () => {}, emit: () => {},
    handle: (channel, action) => handlers.set(channel, action), send: (chat, prompt) => store.send(chat, prompt), services }).start();
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crc-"));
  conversations = new Map(); histories = new Map(); active = []; listeners = []; handlers = new Map(); answers = []; asked = [];
});
afterEach(async () => { await closeShareControl(); delete process.env[SERVE_KEY_ENV]; await rm(root, { recursive: true, force: true }); });

function finish(conversationId: string, text: string) {
  const conversation = conversations.get(conversationId)!;
  const runId = conversation.runs.at(-1)!;
  histories.set(conversationId, [...histories.get(conversationId) ?? [], { id: runId, index: conversation.runs.length - 1, events: [
    { seq: 1, ts: Date.now(), type: "run_start", runId, model: "m", prompt: "p", attachments: [], restored: false },
    { seq: 2, ts: 2, type: "text", delta: text },
    { seq: 9, ts: 9, type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 5 },
  ] }]);
  active = active.filter((run) => run.runId !== runId);
  for (const listener of listeners) listener.ended?.({ conversationId, runId, status: "complete" });
}

type Reply = { result?: unknown; error?: { code: string; message: string } };
async function call(method: string, params: Record<string, unknown> = {}, token?: string): Promise<Reply> {
  const discovery = JSON.parse(await readFile(join(root, "crew", "share", "control.json"), "utf8")) as { socket: string };
  return new Promise((resolve, reject) => {
    const socket = connect(discovery.socket);
    let buffer = "";
    socket.on("data", (chunk) => { buffer += chunk.toString(); if (buffer.includes("\n")) { socket.end(); resolve(JSON.parse(buffer) as Reply); } });
    socket.on("error", reject);
    socket.write(`${JSON.stringify({ id: 1, ...(token ? { token } : {}), method, params })}\n`);
  });
}
const key = async (scope: "read" | "control" = "control") => ((await handlers.get("desktop:crew-share:createKey")!("tests", scope, 1)) as { token: string }).token;

async function seed() {
  const nova = await store.saveBot(null, { name: "Nova", role: "Engineer", personality: "You code.", model: "experiential-large", color: "green" });
  const orin = await store.saveBot(null, { name: "Orin", role: "Researcher", personality: "You check.", model: "experiential-small", color: "blue" });
  const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id], responder: "lead", instructions: "" });
  return { nova, orin, channel };
}

describe("Pairing and keys", () => {
  it("lets a client in only when the user allows it, and scopes what its key may do", async () => {
    await start();
    await seed();
    expect((await call("list")).error?.code).toBe("unauthorized");
    expect((await call("hello")).result).toMatchObject({ protocol: 2, pairing: true });
    expect((await call("pair", { name: "exp-code CLI", scope: "read", pid: process.pid, parentPid: process.ppid })).error?.code).toBe("forbidden");
    answers = [true];
    const paired = (await call("pair", { name: "exp-code CLI", scope: "read", pid: process.pid })).result as { token: string; key: { id: string; scope: string } };
    expect(asked.at(-1)!.message).toBe("Allow exp-code CLI to control your Crew?");
    expect(asked.at(-1)!.detail).toContain(`Process ${process.pid}`);
    expect(paired.key.scope).toBe("read");
    expect((await call("list", {}, paired.token)).result).toMatchObject({ bots: [{ name: "Nova" }, { name: "Orin" }] });
    expect((await call("send", { target: "Nova", text: "hi" }, paired.token)).error?.code).toBe("forbidden");
    const control = await key();
    const listed = (await call("tokens.list", {}, control)).result as { keys: Record<string, unknown>[] };
    expect(listed.keys).toHaveLength(2);
    expect(JSON.stringify(listed)).not.toContain("hash");
    expect((await call("tokens.revoke", { id: paired.key.id }, control)).result).toMatchObject({ revoked: { id: paired.key.id } });
    expect((await call("list", {}, paired.token)).error?.code).toBe("unauthorized");
    const saved = await readFile(join(root, "crew", "share", "tokens.json"), "utf8");
    expect(saved).not.toContain(control.split("_")[2]);
  });

  it("headless: refuses pairing and trusts only the key its launcher registered", async () => {
    const secret = "s".repeat(43);
    process.env[SERVE_KEY_ENV] = `abcdefabcdef:${createHash("sha256").update(secret).digest("hex")}`;
    await start({ headless: true });
    expect((await call("pair", { name: "x" })).error?.code).toBe("forbidden");
    expect((await call("whoami", {}, `ect_abcdefabcdef_${secret}`)).result).toMatchObject({ key: { origin: "serve", scope: "control" }, app: { headless: true } });
  });

  it("asks once per bot run, and only for a bot the user allowed", async () => {
    await start();
    const { nova } = await seed();
    const control = await key();
    await call("send", { target: "Nova", text: "work" }, control);
    const runId = active[0]!.runId;
    const bot = { id: nova.id, runId };
    expect((await call("pair", { name: "exp-code CLI", bot })).error?.message).toContain("may not control Crew");
    await call("crewControl", { target: "Nova", allowed: true }, control);
    answers = [true];
    const first = (await call("pair", { name: "exp-code CLI", bot })).result as { token: string };
    const second = (await call("pair", { name: "exp-code CLI", bot })).result as { token: string };
    expect(asked).toHaveLength(1);
    expect(asked[0]!.message).toBe("Let Nova control your Crew during this run?");
    expect((await call("list", {}, second.token)).result).toBeTruthy();
    expect((await call("tokens.list", {}, first.token)).error?.code).toBe("forbidden");
    expect((await call("pair", { name: "x", bot: { id: nova.id, runId: "nope" } })).error?.code).toBe("forbidden");
    finish(nova.conversationId, "done");
    expect((await call("list", {}, first.token)).error?.code).toBe("unauthorized");
  });

  it("throttles prompts and words the question plainly", async () => {
    const throttle = new PairingThrottle(2);
    let release!: () => void;
    const open = throttle.run(() => new Promise<void>((resolve) => { release = resolve; }));
    await expect(throttle.run(async () => {})).rejects.toThrow(/waiting for the user's answer/);
    release(); await open;
    await throttle.run(async () => {});
    await expect(throttle.run(async () => {})).rejects.toThrow(/Too many/);
    expect(pairingQuestion({ name: "ci", scope: "read", pid: null, parentPid: 7 }, "bash").detail).toContain("started by: bash");
    const tokens = new ControlTokenStore({ read: async () => null, write: async () => {} });
    await expect(tokens.mint({ name: "x", scope: "control", origin: "created", days: 400 })).rejects.toThrow(/180 days/);
  });
});

describe("Fleet", () => {
  it("pauses and resumes, refusing sends from the socket and the window alike", async () => {
    await start();
    const { nova } = await seed();
    const control = await key();
    expect((await call("hold", { targets: ["Nova"], kind: "bot", paused: true, dryRun: true }, control)).result).toMatchObject({ wouldChange: [{ name: "Nova" }] });
    await call("hold", { targets: ["Nova"], kind: "bot", paused: true }, control);
    expect((await call("send", { target: "Nova", text: "hi" }, control)).error).toMatchObject({ code: "forbidden" });
    await expect(store.send({ kind: "bot", id: nova.id }, "hi")).rejects.toThrow("Nova is paused");
    await expect(store.send({ kind: "channel", id: store.roster().channels[0]!.id }, "hi")).rejects.toThrow("Nova is paused");
    expect((await call("status", {}, control)).result).toMatchObject({ entries: expect.arrayContaining([expect.objectContaining({ name: "Nova", state: "paused" })]) });
    await call("hold", { all: true, paused: false }, control);
    expect((await call("send", { target: "Nova", text: "hi" }, control)).result).toMatchObject({ status: "started" });
  });

  it("creates, changes and deletes bots and channels, with dry runs and checks", async () => {
    await start();
    await seed();
    const control = await key();
    expect((await call("bots.create", { name: "Kit", model: "nope" }, control)).error?.code).toBe("invalid");
    expect((await call("bots.create", { name: "Kit", role: "Tester", model: "experiential/experiential-small" }, control)).result).toMatchObject({ bot: { name: "Kit", model: "experiential-small", state: "idle" } });
    expect((await call("bots.setModel", { target: "Kit", model: "experiential-large" }, control)).result).toMatchObject({ from: "experiential-small", to: "experiential-large" });
    expect((await call("bots.update", { target: "Kit", role: "QA" }, control)).result).toMatchObject({ bot: { role: "QA" } });
    expect((await call("channels.create", { name: "Test", lead: "Kit", members: ["Orin"] }, control)).result).toMatchObject({ channel: { lead: "Kit", members: ["Orin"] } });
    expect((await call("bots.delete", { targets: ["Kit"] }, control)).error?.message).toContain("leads a channel");
    await call("channels.update", { target: "Test", lead: "Orin", members: ["Nova"] }, control);
    expect((await call("bots.delete", { targets: ["Kit"], dryRun: true }, control)).result).toMatchObject({ wouldDelete: [{ name: "Kit" }] });
    expect(store.roster().bots).toHaveLength(3);
    await call("bots.delete", { targets: ["Kit"] }, control);
    expect(store.roster().bots.map((bot) => bot.name)).toEqual(["Nova", "Orin"]);
    expect((await call("bots.get", { target: "Nova" }, control)).result).toMatchObject({ channels: [{ name: "Launch", lead: true }, { name: "Test", lead: false }], conversations: [{ current: true }] });
    expect((await call("threads", { target: "Launch" }, control)).result).toMatchObject({ threads: [{ current: true }] });
  });

  it("dedupes a send id, searches transcripts and feeds events", async () => {
    await start();
    const { nova } = await seed();
    const control = await key();
    const feed = (await call("events.next", {}, control)).result as { last: number };
    const first = (await call("send", { target: "Nova", text: "find the needle", sendId: "retry-0001" }, control)).result as { runId: string };
    finish(nova.conversationId, "The needle is here.");
    expect((await call("send", { target: "Nova", text: "find the needle", sendId: "retry-0001" }, control)).result).toMatchObject({ runId: first.runId, status: "duplicate" });
    expect(conversations.get(nova.conversationId)!.runs).toHaveLength(1);
    expect((await call("search", { query: "NEEDLE" }, control)).result).toMatchObject({ hits: [{ target: { name: "Nova" }, field: "reply" }] });
    await vi.waitFor(async () => {
      const events = (await call("events.next", { after: feed.last }, control)).result as { events: { kind: string; reply?: string }[] };
      expect(events.events.map((event) => event.kind)).toEqual(expect.arrayContaining(["run.started", "run.ended"]));
    });
  });

  it("backs up the roster on every save and restores a backup", async () => {
    await start();
    await seed();
    const control = await key();
    const count = async () => ((await call("config.backups", {}, control)).result as { backups: unknown[] }).backups.length;
    // Seeding saves three times and backups follow a debounced file watch, so one to three may land:
    // wait for the backup of its last save (two bots and the channel) before counting.
    const list = async () => ((await call("config.backups", {}, control)).result as { backups: { bots: number; channels: number }[] }).backups;
    await vi.waitFor(async () => expect((await list()).some((backup) => backup.bots === 2 && backup.channels === 1)).toBe(true), { timeout: 3000 });
    const before = await count();
    expect((await readdir(join(root, "crew", "backups"))).every((name) => BACKUP_NAME.test(name))).toBe(true);
    await store.saveBot(null, { name: "Kit", role: "", personality: "", model: "experiential-large", color: "rose" });
    await vi.waitFor(async () => expect(await count()).toBe(before + 1), { timeout: 3000 });
    const backups = ((await call("config.backups", {}, control)).result as { backups: { name: string; bots: number }[] }).backups;
    const target = backups.find((backup) => backup.bots === 2)!;
    expect((await call("config.restore", { name: target.name, dryRun: true }, control)).result).toMatchObject({ dryRun: true, bots: 2, current: { bots: 3 } });
    expect((await call("config.restore", { name: target.name }, control)).result).toMatchObject({ restored: true });
    expect(store.roster().bots.map((bot) => bot.name)).toEqual(["Nova", "Orin"]);
    expect((await call("config.restore", { name: "../x" }, control)).error?.code).toBe("invalid");
  });
});
