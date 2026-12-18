import { randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Conversation, Turn } from "../../shared.js";
import { CrewRosterStore, type CrewHost, type CrewRunPlan } from "../crew.js";
import type { RunListener } from "../service.js";
import { CrewFeatureHost } from "./host.js";
import { localDay } from "./knowledge-io.js";
import { memory } from "./memory.js";
import { testServices } from "./services.js";

let root: string;
let roster: CrewRosterStore;
let handlers: Map<string, (...args: unknown[]) => unknown>;
let listeners: RunListener[];
let host: CrewFeatureHost;
const conversations = new Map<string, Conversation>();
const histories = new Map<string, Turn[]>();
let gateway: { baseUrl: string; apiKey: string } | null = null;
let search: ((query: string, options: { botId?: string; limit?: number }) => Promise<{ conversationId: string; turnIndex: number; snippet: string }[]>) | undefined;
const today = localDay();

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-memory-"));
  handlers = new Map(); listeners = []; histories.clear(); gateway = null; search = undefined;
  const app: CrewHost = {
    store: {
      newConversation: async () => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors: [] };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => conversations.get(id)!, save: async () => {}, setConnectors: async (id) => conversations.get(id)!,
    },
    send: async (id) => conversations.get(id)!, deleteConversation: async (id) => { conversations.delete(id); },
    connectedAccounts: async () => [], confirm: async () => true, changed: () => {},
  };
  roster = new CrewRosterStore(join(root, "crew"), app);
  await roster.load();
  host = new CrewFeatureHost([memory], {
    root: join(root, "crew"), roster, emit: () => {}, listen: (listener) => listeners.push(listener),
    handle: (channel, action) => { handlers.set(channel, action); }, send: vi.fn(),
    services: testServices({ workingDirectory: async () => root, gateway: async () => gateway, skillLibrary: {} as never, reveal: async () => {}, openPath: async () => {},
      pickFiles: async () => [], pickSaveTarget: async () => null, confirm: async () => true, history: async (id) => histories.get(id) ?? [],
      get search() { return search; } }),
  });
  await host.start();
});
afterEach(async () => { vi.unstubAllGlobals(); await rm(root, { recursive: true, force: true }); });

const call = (name: string, ...args: unknown[]) => handlers.get(`desktop:crew-memory:${name}`)!(...args) as Promise<any>;
const newBot = (name: string) => roster.saveBot(null, { name, role: "", personality: "", model: "m", color: "green" });
const planFor = (bot: Awaited<ReturnType<typeof newBot>>, extra: Partial<CrewRunPlan> = {}): CrewRunPlan =>
  ({ chat: { kind: "bot", id: bot.id }, conversationId: bot.conversationId, prompt: "", speaker: roster.roster().bots.find((b) => b.id === bot.id)!, teammates: [], ...extra });
async function tool(plan: CrewRunPlan, name: string, args: Record<string, unknown>) {
  const session = (await host.extend(plan)).tools![0]!;
  return session.call(name, args, new AbortController().signal, async () => false) as Promise<string>;
}
const memoryPath = (botId: string) => join(root, "crew", "memory", "bots", botId, "MEMORY.md");

it("saves a fact owner-only, loads it into the next run, and Forget removes it", async () => {
  const nova = await newBot("Nova");
  const plan = planFor(nova);
  const additions = await host.extend(plan);
  expect(additions.tools![0]!.tools.map((entry) => entry.name)).toEqual(["memory_update", "memory_recall", "memory_log", "memory_topic", "session_search", "session_read", "propose_team_memory"]);
  const out = await tool(plan, "memory_update", { action: "add", text: "Prefers tea over coffee" });
  expect(out).toMatch(/^Saved to memory: - \d{4}-\d{2}-\d{2} · Prefers tea over coffee\n\(change bot:[\w-]+:\w+\)$/);
  expect((await stat(memoryPath(nova.id))).mode & 0o777).toBe(0o600);
  expect((await host.extend(plan)).instructions).toContain(`- ${today} · Prefers tea over coffee`);
  const overview = await call("overview", nova.id);
  expect(overview.entries.map((entry: { text: string }) => entry.text)).toEqual(["Prefers tea over coffee"]);
  await call("forget", { kind: "bot", id: nova.id }, "MEMORY.md", overview.entries[0].line);
  expect((await host.extend(plan)).instructions).not.toContain("Prefers tea");
});

it("stores keys redacted, replaces and removes entries, and undoes one change", async () => {
  const nova = await newBot("Nova");
  const plan = planFor(nova);
  await tool(plan, "memory_update", { action: "add", text: "Deploy key is xpl_live_abcdef123456 and sk-proj-ABCDEFGHIJKLMNOPQRSTUV" });
  const stored = await readFile(memoryPath(nova.id), "utf8");
  expect(stored).not.toMatch(/xpl_live|sk-proj/);
  expect(stored).toContain("[redacted]");
  await tool(plan, "memory_update", { action: "add", text: "Lives in Lisbon" });
  const replaced = await tool(plan, "memory_update", { action: "replace", old_text: "Lisbon", text: "Lives in Porto" });
  expect(await readFile(memoryPath(nova.id), "utf8")).toContain("Lives in Porto");
  await expect(tool(plan, "memory_update", { action: "remove", old_text: "Madrid" })).rejects.toThrow(/No entry matches/);
  const id = /:(\w+)\)$/.exec(replaced)![1];
  expect(await call("undo", { kind: "bot", id: nova.id }, id)).toBe("Undid that change to MEMORY.md.");
  expect(await readFile(memoryPath(nova.id), "utf8")).toContain("Lives in Lisbon");
  await expect(call("undo", { kind: "bot", id: nova.id }, id)).rejects.toThrow(/already undone/);
  const journal = await call("journal", { kind: "bot", id: nova.id });
  expect(journal[0]).toMatchObject({ who: "You", source: "undo" });
});

it("refuses a save over a file that changed since it was read", async () => {
  const nova = await newBot("Nova");
  const owner = { kind: "bot", id: nova.id };
  const first = await call("read", owner, "MEMORY.md");
  expect(await call("save", owner, "MEMORY.md", "# Mine\n", first.hash)).toMatchObject({ ok: true });
  const conflict = await call("save", owner, "MEMORY.md", "# Other\n", first.hash);
  expect(conflict).toMatchObject({ ok: false, current: { text: "# Mine\n" } });
});

it("logs, keeps topics and per-conversation notes, and recalls them by words and date", async () => {
  const nova = await newBot("Nova");
  const plan = planFor(nova);
  expect(await tool(plan, "memory_log", { text: "Shipped the eu-west-1 release" })).toBe("Logged.");
  await tool(plan, "memory_topic", { action: "write", name: "Clients", text: "Client list\n- Acme pays net 30\n" });
  await tool(plan, "memory_update", { action: "add", text: "Draft the launch plan first", scope: "thread" });
  const instructions = (await host.extend(plan)).instructions!;
  expect(instructions).toContain("- clients: Client list");
  expect(instructions).toContain("### Notes for this conversation only");
  expect(instructions).not.toContain("eu-west-1");
  expect(await tool(plan, "memory_recall", { query: "eu-west-1 release", since: "24h" })).toContain(`[log ${today}]`);
  expect(await tool(plan, "memory_recall", { query: "acme" })).toContain("[topic clients] - Acme pays net 30");
  expect(await tool(plan, "memory_topic", { action: "read", name: "clients" })).toContain("Acme");
});

it("archives older entries when MEMORY.md would not load whole, and tidies expired ones", async () => {
  const nova = await newBot("Nova");
  const plan = planFor(nova);
  for (let index = 0; index < 7; index += 1) await tool(plan, "memory_update", { action: "add", text: `${index} ${"x".repeat(990)}` });
  const out = await tool(plan, "memory_update", { action: "add", text: `The newest fact ${"y".repeat(990)}` });
  expect(out).toMatch(/older (entry|entries) moved to the archive/);
  const overview = await call("overview", nova.id);
  expect(overview.capacity.cutLines).toBe(0);
  expect(await readFile(join(root, "crew", "memory", "bots", nova.id, "archive.md"), "utf8")).toContain("0 xxx");
  expect(await call("tidy", nova.id)).toBe("Nothing to tidy.");
});

it("turns memory off per bot: no tools, nothing loaded; team memory and About the user load in a channel", async () => {
  const nova = await newBot("Nova"), orin = await newBot("Orin");
  const channel = await roster.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id], instructions: "", folder: { kind: "private" }, responder: "lead" });
  const plan = planFor(nova, { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, channel, teammates: [] });
  const pending = await tool(plan, "propose_team_memory", { kind: "decision", name: "Launch", detail: "Launch is on March 3" });
  expect(pending).toMatch(/^Waiting for the user's approval/);
  const proposal = /\(proposal (\w+)\)$/.exec(pending)![1]!;
  expect((await host.extend(planFor(orin, { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, channel }))).instructions).not.toContain("Launch is on March 3");
  await call("acceptProposal", proposal);
  await expect(call("acceptProposal", proposal)).rejects.toThrow(/already accepted/);
  await tool(plan, "memory_update", { action: "prefer", text: "Wants answers in bullet points" });
  const orinPlan = planFor(orin, { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, channel });
  const instructions = (await host.extend(orinPlan)).instructions!;
  expect(instructions).toContain("Launch: Launch is on March 3 · kind decision · by Nova");
  expect(instructions).toContain("Wants answers in bullet points · by Nova");
  await expect(tool(planFor(nova), "propose_team_memory", { kind: "term", name: "x", detail: "y" })).rejects.toThrow(/belongs to a channel/);
  await call("setEnabled", orin.id, false);
  const off = await host.extend(planFor(orin));
  expect(off.tools).toBeUndefined();
  expect(off.instructions).toBeUndefined();
  const team = await call("team", channel.id);
  await call("edit", { kind: "channel", id: channel.id }, "MEMORY.md", team.entries[0].line, { pinned: true });
  const pinned = (await call("team", channel.id)).entries[0];
  expect(pinned.pinned).toBe(true);
  // Editing keeps the earlier text as a version that can be restored.
  await call("edit", { kind: "channel", id: channel.id }, "MEMORY.md", pinned.line, { text: "Launch: moved to March 10" });
  const edited = await call("team", channel.id);
  expect(edited.versions[edited.entries[0].line]).toEqual([expect.objectContaining({ text: "Launch: Launch is on March 3" })]);
  await call("restoreVersion", channel.id, edited.entries[0].line, "Launch: Launch is on March 3");
  expect((await call("team", channel.id)).entries[0]).toMatchObject({ text: "Launch: Launch is on March 3", pinned: true, kind: "decision" });
});

const turn = (id: string, index: number, at: number, prompt: string, reply: string): Turn => ({ id, index, events: [
  { seq: 1, ts: at, type: "run_start", runId: id, model: "m", prompt, attachments: [], restored: false },
  { seq: 2, ts: at + 1, type: "text", delta: reply },
  { seq: 3, ts: at + 2, type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 1 },
] });

it("recalls topic notes and earlier chats before the message, and gives teammates their own memory", async () => {
  const nova = await newBot("Nova"), orin = await newBot("Orin");
  const channel = await roster.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id], instructions: "", folder: { kind: "private" }, responder: "lead" });
  await tool(planFor(nova), "memory_topic", { action: "write", name: "Clients", text: "Client list\n- Acme pays invoices net 30\n" });
  histories.set(channel.conversationId, [turn("r1", 0, Date.now() - 3_600_000, "Which region do we deploy Acme to?", "Acme deploys to eu-west-1.")]);
  const plan = planFor(nova, { prompt: "When does Acme pay its invoices, and which region?" });
  const additions = await host.extend(plan);
  expect(additions.context).toContain("topic clients: Acme pays invoices net 30");
  expect(additions.context).toContain("Launch, a member: Which region do we deploy Acme to?");
  expect(additions.instructions).not.toContain("net 30");
  await tool(planFor(orin), "memory_update", { action: "add", text: "Orin writes in British English" });
  const lead = planFor(nova, { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, channel, teammates: [roster.roster().bots.find((b) => b.id === orin.id)!] });
  const team = await host.extend(lead);
  expect(team.teammateInstructions?.[orin.id]).toContain("Orin writes in British English");
  expect(team.teammateInstructions?.[orin.id]).toContain('Team memory of "Launch"');
});

it("searches earlier conversations through the app's index when present, else the saved history", async () => {
  const nova = await newBot("Nova");
  histories.set(nova.conversationId, [turn("a", 0, Date.parse("2026-12-01T10:00:00"), "The staging password rotation happens on Fridays", "Noted."),
    turn("b", 1, Date.now() - 60_000, "Lunch plans?", "Tacos.")]);
  const plan = planFor(nova);
  const fallback = await tool(plan, "session_search", { query: "rotation fridays" });
  expect(fallback).toContain("password rotation happens on Fridays");
  expect(fallback).toContain(`(conversation ${nova.conversationId}, turn 0)`);
  expect(await tool(plan, "session_search", { query: "rotation fridays", since: "24h" })).toMatch(/^No earlier conversation matches/);
  expect(await tool(plan, "session_read", { conversation: nova.conversationId, turn: 0 })).toContain("Nova: Noted.");
  expect(await tool(plan, "session_read", { conversation: "someone-elses", turn: 0 })).toBe("No such conversation.");
  search = vi.fn(async () => [{ conversationId: nova.conversationId, turnIndex: 1, snippet: "Tacos, from the index" }, { conversationId: "other-bot", turnIndex: 0, snippet: "private" }]);
  const indexed = await tool(plan, "session_search", { query: "lunch" });
  expect(indexed).toContain("Tacos, from the index");
  expect(indexed).not.toContain("private");
  expect(search).toHaveBeenCalledWith("lunch", { botId: nova.id, limit: 36 });
});

it("notices facts after turns with the helper model, checks them, and proposes facts about the user", async () => {
  const nova = await newBot("Nova");
  histories.set(nova.conversationId, [turn("run-1", 0, Date.now(), "I'm vegetarian, and our launch is on March 3. My key is xpl_secret_abcdef123", "Got it.")]);
  gateway = { baseUrl: "http://gateway.test/v1", apiKey: "xpl_test" };
  const answer = { facts: [
    { text: "Is vegetarian", quote: "I'm vegetarian", core: true, about_person: true },
    { text: "Launch is on March 3", quote: "our launch is on March 3", core: true },
    { text: "Launch is on March 9", quote: "launch is soon", core: true },
    { text: "Key is xpl_secret_abcdef123", quote: "My key is xpl_secret_abcdef123", core: true },
  ] };
  const fetch = vi.fn(async (url: string) => (url.endsWith("/models")
    ? new Response(JSON.stringify({ data: [{ id: "experiential-small" }, { id: "m" }] }))
    : new Response(`data: ${JSON.stringify({ choices: [{ delta: { content: JSON.stringify(answer) } }] })}\n\ndata: [DONE]\n`)));
  vi.stubGlobal("fetch", fetch);
  for (const listener of listeners) listener.started?.({ conversationId: nova.conversationId, runId: "run-1" });
  await host.extend(planFor(nova));
  for (const listener of listeners) listener.ended?.({ conversationId: nova.conversationId, runId: "run-1", status: "complete" });
  await vi.waitFor(async () => expect(JSON.parse(await readFile(join(root, "crew", "memory", "capture-pending.json"), "utf8"))).toHaveLength(1));
  expect(await call("tidy", nova.id)).toBe("Nothing to tidy.");
  const posted = fetch.mock.calls.find((call) => String(call[0]).endsWith("/chat/completions")) as unknown as [string, RequestInit];
  const body = JSON.parse(String(posted[1].body));
  expect(body.model).toBe("experiential-small");
  const stored = await readFile(memoryPath(nova.id), "utf8");
  expect(stored).toContain("Launch is on March 3 (noticed)");
  expect(stored).not.toMatch(/March 9|xpl_secret/);
  const [proposal] = await call("proposals", { target: "about" });
  expect(proposal).toMatchObject({ text: "Is vegetarian", from: "Nova" });
  expect((await call("about")).memory.text).toBe("");
  await call("acceptProposal", proposal.id);
  expect((await call("about")).memory.text).toContain("Is vegetarian · by Nova");
  expect((await call("overview", nova.id)).upkeep).toMatchObject({ on: true, noticed: { count: 2 }, problem: null });
});

it("keeps instruction history and offers the version before a change", async () => {
  const nova = await newBot("Nova");
  await call("snapshot");
  await roster.saveBot(nova.id, { name: "Nova", role: "", personality: "Be brief.", model: "m", color: "green" });
  await call("snapshot");
  const { history } = await call("overview", nova.id);
  expect(history.map((row: { personality: string; changed: string[] }) => [row.personality, row.changed])).toEqual([["Be brief.", ["instructions"]], ["", []]]);
  expect(await call("confirmRestore", nova.id, history[0].at)).toMatchObject({ personality: "" });
  await expect(call("confirmRestore", nova.id, history[1].at)).rejects.toThrow(/unavailable/);
});
