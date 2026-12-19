import { randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Conversation, DesktopEvent } from "../../shared.js";
import { CrewRosterStore, type CrewHost } from "../crew.js";
import type { RunListener } from "../service.js";
import { hello } from "./hello.fixture.js";
import { CrewFeatureHost, checkFeatures } from "./host.js";
import { crewFeatures } from "./index.js";
import { defineCrewFeature } from "./types.js";

let root: string;
let roster: CrewRosterStore;
let events: DesktopEvent[];
let handlers: Map<string, (...args: unknown[]) => unknown>;
let listeners: RunListener[];
const conversations = new Map<string, Conversation>();

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-features-"));
  events = []; handlers = new Map(); listeners = [];
  const host: CrewHost = {
    store: {
      newConversation: async () => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors: [] };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => conversations.get(id)!,
      save: async () => {},
      setConnectors: async (id) => conversations.get(id)!,
    },
    send: async (id) => conversations.get(id)!,
    deleteConversation: async (id) => { conversations.delete(id); },
    connectedAccounts: async () => [],
    confirm: async () => true,
    changed: () => events.push({ type: "crew-roster" }),
  };
  roster = new CrewRosterStore(join(root, "crew"), host);
  await roster.load();
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

function start(features = [hello]) {
  const app = new CrewFeatureHost(features, {
    root: join(root, "crew"), roster, emit: (event) => events.push(event), listen: (listener) => listeners.push(listener),
    handle: (channel, action) => { handlers.set(channel, action); }, send: vi.fn(),
    stop: vi.fn(async () => {}), working: () => false, connectorSessions: async () => [], workspace: async () => ({ path: root, private: true, updatedAt: 0 }), gateway: vi.fn(), workingDirectory: vi.fn(), history: vi.fn(),
  });
  return { app, ready: app.start() };
}
const bot = (name: string) => ({ name, role: "", personality: "", model: "m", color: "green" as const });

it("ships a valid registry and refuses bad or duplicate feature ids", () => {
  expect(() => checkFeatures(crewFeatures)).not.toThrow();
  expect(crewFeatures.some((feature) => feature.id === "hello")).toBe(false);
  expect(() => checkFeatures([hello, hello])).toThrow(/Two Crew features use the id "hello"/);
  expect(() => checkFeatures([{ ...hello, id: "Hello" }])).toThrow(/must be lowercase/);
  expect(() => checkFeatures([{ ...hello, handlers: { "bad name": () => 1 } }])).toThrow(/invalid handler name/);
});

it("registers a feature's namespaced handlers and keeps its data in its own folder", async () => {
  await start().ready;
  expect([...handlers.keys()]).toEqual(["desktop:crew-hello:greet", "desktop:crew-hello:count"]);
  expect(await handlers.get("desktop:crew-hello:greet")!("Ada")).toBe("Hello, Ada!");
  await expect(handlers.get("desktop:crew-hello:greet")!(42)).rejects.toThrow(/Say whom to greet/);
  expect(await handlers.get("desktop:crew-hello:count")!()).toBe(1);
  expect(JSON.parse(await readFile(join(root, "crew", "hello", "greetings.json"), "utf8"))).toEqual({ count: 1 });
  expect((await stat(join(root, "crew", "hello"))).mode & 0o777).toBe(0o700);
  expect(events).toContainEqual({ type: "crew-feature", feature: "hello", name: "greeted", payload: { name: "Ada" } });
});

it("adds a feature's instructions and tools to a run, and its tool saves data on the bot", async () => {
  const { app, ready } = start();
  await ready;
  const nova = await roster.saveBot(null, bot("Nova"));
  const plan = { chat: { kind: "bot" as const, id: nova.id }, conversationId: nova.conversationId, prompt: "hello", speaker: nova, teammates: [] };
  const additions = await app.extend(plan);
  expect(additions.instructions).toBe("When the user says hello, wave with the hello_wave tool. You are Nova.");
  const [session] = additions.tools!;
  expect(session!.tools).toEqual([{ name: "hello_wave", description: expect.any(String), schema: expect.objectContaining({ type: "object" }), readOnly: false }]);
  const confirm = vi.fn(async () => true);
  expect(await session!.call("hello_wave", {}, new AbortController().signal, confirm)).toBe("Nova waved (1 so far).");
  expect(await session!.call("hello_wave", {}, new AbortController().signal, confirm)).toBe("Nova waved (2 so far).");
  expect(confirm).not.toHaveBeenCalled();
  expect(roster.roster().bots[0]?.extensions).toEqual({ hello: { waves: 2 } });
});

it("adds recalled context and per-teammate instructions from features", async () => {
  const recall = { ...hello, id: "recall", tools: undefined, instructions: undefined,
    context: async (plan: { speaker: { name: string } }) => `${plan.speaker.name} remembers tea.`,
    teammateInstructions: (_plan: unknown, teammate: { name: string }) => teammate.name === "Orin" ? "Orin remembers coffee." : undefined };
  const { app, ready } = start([recall]);
  await ready;
  const nova = await roster.saveBot(null, bot("Nova"));
  const orin = await roster.saveBot(null, bot("Orin"));
  const wren = await roster.saveBot(null, bot("Wren"));
  const additions = await app.extend({ chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, prompt: "hi", speaker: nova, teammates: [orin, wren] });
  expect(additions.context).toBe("Nova remembers tea.");
  expect(additions.teammateInstructions).toEqual({ [orin.id]: "Orin remembers coffee." });
});

it("asks before a first-use tool, and refuses a tool named like exp-code's own", async () => {
  const asking = defineCrewFeature({ id: "asking", title: "Asking", tools: () => [{ name: "ask_twice", description: "d", parameters: { type: "object" }, run: () => "done" }] });
  const { app, ready } = start([asking]);
  await ready;
  const nova = await roster.saveBot(null, bot("Nova"));
  const plan = { chat: { kind: "bot" as const, id: nova.id }, conversationId: nova.conversationId, prompt: "", speaker: nova, teammates: [] };
  const [session] = (await app.extend(plan)).tools!;
  const confirm = vi.fn(async () => false);
  await expect(session!.call("ask_twice", { a: 1 }, new AbortController().signal, confirm)).rejects.toThrow(/declined/);
  expect(confirm).toHaveBeenCalledWith({ provider: "crew-asking", providerName: "Asking", account: "Nova", tool: "ask_twice", arguments: { a: 1 }, connectionId: "crew" }, expect.any(AbortSignal));
  const clash = defineCrewFeature({ id: "clash", title: "Clash", tools: () => [{ name: "bash", description: "d", parameters: {}, run: () => "" }] });
  const other = new CrewFeatureHost([clash], { root, roster, emit: () => {}, listen: () => {}, handle: () => {}, send: vi.fn(), stop: vi.fn(async () => {}), working: () => false, connectorSessions: async () => [], workspace: async () => ({ path: root, private: true, updatedAt: 0 }), gateway: vi.fn(), workingDirectory: vi.fn(), history: vi.fn() });
  await expect(other.extend(plan)).rejects.toThrow(/"bash" is one of exp-code's own tools/);
});

it("calls lifecycle hooks with the chat, marks a finished chat unread and migrates extension data", async () => {
  const nova = await roster.saveBot(null, bot("Nova"));
  await roster.setExtension({ kind: "bot", id: nova.id }, "hello", 3);
  const started = vi.fn(), ended = vi.fn(), deleted = vi.fn(), ready = vi.fn();
  const watcher = defineCrewFeature({ id: "watcher", title: "Watcher", onReady: ready, onRunStart: started, onRunEnd: ended, onConversationDeleted: deleted });
  await start([hello, watcher]).ready;
  expect(ready).toHaveBeenCalledOnce();
  expect(roster.roster().bots[0]?.extensions.hello).toEqual({ waves: 3 });
  const run = { conversationId: nova.conversationId, runId: randomUUID() };
  for (const listener of listeners) listener.started?.(run);
  for (const listener of listeners) listener.ended?.({ ...run, status: "complete" });
  for (const listener of listeners) listener.deleted?.("some-conversation");
  await vi.waitFor(() => expect(ended).toHaveBeenCalled());
  const chat = { kind: "bot", id: nova.id };
  expect(started).toHaveBeenCalledWith({ chat, ...run }, expect.objectContaining({ id: "watcher" }));
  expect(ended).toHaveBeenCalledWith({ chat, ...run, status: "complete" }, expect.objectContaining({ id: "watcher" }));
  await vi.waitFor(() => expect(deleted).toHaveBeenCalledWith("some-conversation", expect.anything()));
  await vi.waitFor(() => expect(roster.roster().bots[0]?.unread).toBe(true));
  expect(events).toContainEqual({ type: "crew-roster" });
});

it("asks for every call of an outbound feature tool, marked sensitive", async () => {
  const { toolSession } = await import("./host.js");
  const sending = defineCrewFeature({ id: "sending", title: "Sending", tools: () => [{ name: "send_out", description: "d", parameters: { type: "object" }, approval: "outbound", run: () => "sent" }] });
  const nova = await roster.saveBot(null, bot("Nova"));
  const plan = { chat: { kind: "bot" as const, id: nova.id }, conversationId: nova.conversationId, prompt: "", speaker: nova, teammates: [] };
  const session = toolSession(sending, sending.tools!(plan, {} as never), plan);
  const confirm = vi.fn(async (_request: { sensitive?: string }) => true);
  expect(await session.call("send_out", {}, new AbortController().signal, confirm)).toBe("sent");
  expect(await session.call("send_out", {}, new AbortController().signal, confirm)).toBe("sent");
  expect(confirm).toHaveBeenCalledTimes(2);
  expect(confirm.mock.calls[0]![0]).toMatchObject({ provider: "crew-sending", tool: "send_out", sensitive: "outbound" });
});

it("decides a dynamic approval per call: a URL wait is outbound, a file wait runs without asking", async () => {
  const { toolSession } = await import("./host.js");
  const waiting = defineCrewFeature({ id: "waiting", title: "Waiting", tools: () => [{ name: "wait_on", description: "d", parameters: { type: "object" },
    approval: (args) => args.kind === "url" ? "outbound" : "never", run: () => "waiting" }] });
  const nova = await roster.saveBot(null, bot("Nova"));
  const plan = { chat: { kind: "bot" as const, id: nova.id }, conversationId: nova.conversationId, prompt: "", speaker: nova, teammates: [] };
  const session = toolSession(waiting, waiting.tools!(plan, {} as never), plan);
  const confirm = vi.fn(async (_request: { sensitive?: string }) => true);
  await session.call("wait_on", { kind: "file" }, new AbortController().signal, confirm);
  expect(confirm).not.toHaveBeenCalled();
  await session.call("wait_on", { kind: "url", url: "https://example.invalid/?q=data" }, new AbortController().signal, confirm);
  expect(confirm.mock.calls[0]![0]).toMatchObject({ sensitive: "outbound" });
});
