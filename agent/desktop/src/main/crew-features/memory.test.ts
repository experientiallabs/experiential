import { randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Conversation } from "../../shared.js";
import { CrewRosterStore, type CrewHost, type CrewRunPlan } from "../crew.js";
import type { RunListener } from "../service.js";
import { CrewFeatureHost } from "./host.js";
import { localDay } from "./knowledge-io.js";
import { memory } from "./memory.js";

let root: string;
let roster: CrewRosterStore;
let handlers: Map<string, (...args: unknown[]) => unknown>;
let listeners: RunListener[];
let host: CrewFeatureHost;
const conversations = new Map<string, Conversation>();
const today = localDay();

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-memory-"));
  handlers = new Map(); listeners = [];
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
    services: { workingDirectory: async () => root, gateway: async () => null, skills: {} as never, reveal: async () => {}, openPath: async () => {},
      pickFiles: async () => [], pickSaveTarget: async () => null, confirm: async () => true },
  });
  await host.start();
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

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
  expect(additions.tools![0]!.tools.map((entry) => entry.name)).toEqual(["memory_update", "memory_recall", "memory_log", "memory_topic"]);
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
  await tool(plan, "memory_update", { action: "add", text: "Launch is on March 3", scope: "team" });
  await tool(plan, "memory_update", { action: "prefer", text: "Wants answers in bullet points" });
  const orinPlan = planFor(orin, { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, channel });
  const instructions = (await host.extend(orinPlan)).instructions!;
  expect(instructions).toContain("Launch is on March 3 · by Nova");
  expect(instructions).toContain("Wants answers in bullet points · by Nova");
  await expect(tool(planFor(nova), "memory_update", { action: "add", text: "x", scope: "team" })).rejects.toThrow(/belongs to a channel/);
  await call("setEnabled", orin.id, false);
  const off = await host.extend(planFor(orin));
  expect(off.tools).toBeUndefined();
  expect(off.instructions).toBeUndefined();
  const team = await call("team", channel.id);
  await call("edit", { kind: "channel", id: channel.id }, "MEMORY.md", team.entries[0].line, { pinned: true });
  expect((await call("team", channel.id)).entries[0].pinned).toBe(true);
});
