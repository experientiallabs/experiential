import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Conversation, CrewBot, DesktopEvent } from "../../shared.js";
import type { Department } from "../../crew-departments.js";
import { CrewRosterStore, type CrewHost, type CrewRunPlan } from "../crew.js";
import { departments, readDepartmentsFile } from "./departments.js";
import { CrewFeatureHost } from "./host.js";

let root: string;
let roster: CrewRosterStore;
let handlers: Map<string, (...args: unknown[]) => unknown>;
let events: DesktopEvent[];
let sent: { id: string; prompt: string }[];
let stopped: string[];
let app: CrewFeatureHost;
const conversations = new Map<string, Conversation>();

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-departments-"));
  handlers = new Map(); events = []; sent = []; stopped = [];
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
  };
  roster = new CrewRosterStore(join(root, "crew"), host);
  await roster.load();
  app = new CrewFeatureHost([departments], {
    root: join(root, "crew"), roster, emit: (event) => events.push(event), listen: vi.fn(),
    handle: (channel, action) => { handlers.set(channel, action); },
    send: vi.fn(async (chat, prompt) => { sent.push({ id: chat.id, prompt }); return conversations.values().next().value!; }),
    stop: async (id) => { stopped.push(id); }, working: () => false, connectorSessions: async () => [], workspace: async (id) => ({ path: join(root, id), private: true, updatedAt: 0 }),
  });
  await app.start();
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

const call = <T>(name: string, ...args: unknown[]) => handlers.get(`desktop:crew-departments:${name}`)!(...args) as Promise<T>;
const bot = (name: string) => roster.saveBot(null, { name, role: "", personality: "", model: "m", color: "green" });
const plan = (speaker: CrewBot): CrewRunPlan => ({ chat: { kind: "bot", id: speaker.id }, conversationId: speaker.conversationId, prompt: "hi", speaker, teammates: [] });

it("creates departments whose bots are exclusive, and refuses duplicate or reserved names", async () => {
  const [nova, orin, wren] = [await bot("Nova"), await bot("Orin"), await bot("Wren")];
  const design = await call<Department>("create", "Design", [nova.id, orin.id]);
  const research = await call<Department>("create", "Research", [orin.id]);
  const list = await call<Department[]>("list");
  expect(list.map((entry) => [entry.name, entry.botIds])).toEqual([["Design", [nova.id]], ["Research", [orin.id]]]);
  await expect(call("create", " design ")).rejects.toThrow(/already exists/);
  await expect(call("create", "General")).rejects.toThrow(/reserved/);
  await expect(call("rename", design.id, "Research")).rejects.toThrow(/already exists/);
  const moved = await call<Department[]>("moveBots", design.id, [wren.id, orin.id]);
  expect(moved.find((entry) => entry.id === research.id)!.botIds).toEqual([]);
  expect(moved.find((entry) => entry.id === design.id)!.botIds).toEqual([nova.id, wren.id, orin.id]);
  expect((await call<Department[]>("setBots", design.id, [nova.id])).find((entry) => entry.id === design.id)!.botIds).toEqual([nova.id]);
  expect(await readDepartmentsFile(join(root, "crew"))).toHaveLength(2);
  expect(events.some((event) => event.type === "crew-feature" && event.name === "changed")).toBe(true);
});

it("adds shared instructions and the chief's role to a member's run, and drops a removed bot", async () => {
  const [nova, orin] = [await bot("Nova"), await bot("Orin")];
  const design = await call<Department>("create", "Design", [nova.id, orin.id]);
  await expect(call("setChief", design.id, randomUUID())).rejects.toThrow(/one of the department's bots/);
  await call("setChief", design.id, nova.id);
  await call("setInstructions", design.id, "Ship on Fridays.");
  await expect(call("setInstructions", design.id, "x".repeat(24_001))).rejects.toThrow(/24,000 bytes/);
  const lead = await app.extend(plan(roster.bot(nova.id)));
  expect(lead.instructions).toContain("chief of the Design department");
  expect(lead.instructions).toContain("Shared instructions for the Design department:\nShip on Fridays.");
  expect((await app.extend(plan(roster.bot(orin.id)))).instructions).toContain("You belong to the Design department.");
  await roster.removeBot(nova.id);
  const [after] = await call<Department[]>("list");
  expect(after!.botIds).toEqual([orin.id]);
  expect(after!.chiefId).toBeNull();
});

it("reorders, arranges, colors, places and sends to each tagged bot's chat", async () => {
  const [nova, orin] = [await bot("Nova"), await bot("Orin")];
  const a = await call<Department>("create", "A", [nova.id, orin.id]);
  const b = await call<Department>("create", "B");
  expect((await call<Department[]>("reorder", [b.id, a.id])).map((entry) => entry.name)).toEqual(["B", "A"]);
  expect((await call<Department>("arrange", a.id, [orin.id, nova.id])).botIds).toEqual([orin.id, nova.id]);
  expect((await call<Department>("setColor", a.id, "violet")).color).toBe("violet");
  await expect(call("setColor", a.id, "chartreuse")).rejects.toThrow(/colors/);
  expect((await call<Department>("setPosition", a.id, { x: 10.4, y: -3 })).position).toEqual({ x: 10, y: -3 });
  expect((await call<Department>("setDefaults", a.id, { model: "fast", instructions: " " })).defaults).toEqual({ model: "fast" });
  expect(await call("send", [nova.id, orin.id], " Status? ")).toBe(2);
  expect(sent).toEqual([{ id: nova.id, prompt: "Status?" }, { id: orin.id, prompt: "Status?" }]);
  await call("remove", b.id);
  expect((await call<Department[]>("list")).map((entry) => entry.name)).toEqual(["A"]);
});

it("pauses a department: its bots' own runs stop, the map send refuses them, and resuming lets them work", async () => {
  const [nova, orin] = [await bot("Nova"), await bot("Orin")];
  const a = await call<Department>("create", "A", [nova.id]);
  expect((await call<Department>("setPaused", a.id, true)).paused).toBe(true);
  expect(await call("paused")).toEqual([nova.id]);
  await departments.onRunStart!({ chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, runId: randomUUID() }, app.context(departments));
  expect(stopped).toEqual([nova.conversationId]);
  expect(events.some((event) => event.type === "crew-feature" && event.name === "paused")).toBe(true);
  await departments.onRunStart!({ chat: { kind: "bot", id: orin.id }, conversationId: orin.conversationId, runId: randomUUID() }, app.context(departments));
  expect(stopped).toHaveLength(1);
  await expect(call("send", [nova.id, orin.id], "hi")).rejects.toThrow(/Nova is paused/);
  await call("setPaused", a.id, false);
  expect(await call("paused")).toEqual([]);
});

it("hands work to another bot's chat within the coordination rule and refuses outside it", async () => {
  const [nova, orin, wren] = [await bot("Nova"), await bot("Orin"), await bot("Wren")];
  const a = await call<Department>("create", "A", [nova.id, orin.id]);
  await call<Department>("create", "B", [wren.id]);
  const session = (await app.extend(plan(roster.bot(nova.id)))).tools![0]!;
  const ask = (target: string) => session.call("hand_off", { bot: target, task: "Draft the notes." }, new AbortController().signal, async () => true);
  expect(await ask("Wren")).toBe("Couldn't reach Wren: each department works on its own.");
  expect(await ask("orin")).toBe("Handed to Orin. It works on it in its own chat.");
  expect(sent.at(-1)).toEqual({ id: orin.id, prompt: "Nova handed you this task:\n\nDraft the notes." });
  await expect(call("setCoordination", { mode: "chiefs", links: [[a.id, "x"]] })).rejects.toThrow(/Link two different/);
  await call("setCoordination", { mode: "all", links: [] });
  expect(await ask("Wren")).toMatch(/^Handed to Wren/);
  expect((await call<{ toId: string }[]>("handOffs")).map((entry) => entry.toId)).toEqual([orin.id, wren.id]);
});

it("remembers facts for a department: user entries at once, bot proposals after review, loaded into its bots' turns", async () => {
  const nova = await bot("Nova");
  const a = await call<Department>("create", "A", [nova.id]);
  type Entry = { id: string; status: string; name: string; updatedAt: number; versions: unknown[]; pinned: boolean };
  let entries = await call<Entry[]>("addMemory", a.id, { kind: "people", name: "Dana", detail: "Owns pricing." });
  expect(entries).toMatchObject([{ status: "accepted", name: "Dana" }]);
  await expect(call("addMemory", a.id, { kind: "pets", name: "x", detail: "y" })).rejects.toThrow(/People, Places/);
  const tools = (await app.extend(plan(roster.bot(nova.id)))).tools!;
  const memory = tools.find((session) => session.tools.some((tool) => tool.name === "propose_department_memory"))!;
  await memory.call("propose_department_memory", { kind: "terms", name: "GA", detail: "General availability." }, new AbortController().signal, async () => true);
  entries = await call<Entry[]>("memory", a.id);
  const pending = entries.find((entry) => entry.status === "pending")!;
  expect((await app.extend(plan(roster.bot(nova.id)))).instructions).not.toContain("GA");
  entries = await call<Entry[]>("acceptMemory", a.id, pending.id);
  const instructions = (await app.extend(plan(roster.bot(nova.id)))).instructions!;
  expect(instructions).toContain("What the A department remembers:");
  expect(instructions).toContain("- [terms] GA: General availability.");
  const dana = entries.find((entry) => entry.name === "Dana")!;
  await expect(call("editMemory", a.id, dana.id, { kind: "people", name: "Dana", detail: "Owns sales." }, 0)).rejects.toThrow(/changed while you were editing/);
  entries = await call<Entry[]>("editMemory", a.id, dana.id, { kind: "people", name: "Dana", detail: "Owns sales." }, dana.updatedAt);
  expect(entries.find((entry) => entry.id === dana.id)!.versions).toHaveLength(1);
  entries = await call<Entry[]>("restoreMemory", a.id, dana.id, 0);
  expect(JSON.stringify(entries)).toContain("Owns pricing.");
});

it("opens a department's group chat and Everyone, and keeps the department's chat in step with its bots", async () => {
  const [nova, orin, wren] = [await bot("Nova"), await bot("Orin"), await bot("Wren")];
  const a = await call<Department>("create", "A", [nova.id, orin.id]);
  await expect(call("openGroup", (await call<Department>("create", "Solo", [wren.id])).id)).rejects.toThrow(/at least two bots/);
  const group = await call<{ channelId: string; left: number }>("openGroup", a.id);
  const channel = () => roster.roster().channels.find((entry) => entry.id === group.channelId)!;
  expect(channel()).toMatchObject({ name: "A", leadId: nova.id, memberIds: [orin.id], extensions: { departments: { auto: a.id } } });
  expect((await call<{ channelId: string }>("openGroup", a.id)).channelId).toBe(group.channelId);
  await call("moveBots", a.id, [wren.id]);
  await expect.poll(() => channel().memberIds).toEqual([orin.id, wren.id]);
  const everyone = await call<{ channelId: string }>("openGroup", "everyone");
  expect(roster.roster().channels.find((entry) => entry.id === everyone.channelId)!.name).toBe("Everyone");
});

it("lets a bot also be in charge of other departments: its run says so, and its own department or a removed bot never counts", async () => {
  const [nova, orin, wren] = [await bot("Nova"), await bot("Orin"), await bot("Wren")];
  const design = await call<Department>("create", "Design", [nova.id]);
  const research = await call<Department>("create", "Research", [orin.id, wren.id]);
  const saved = await call<Department[]>("setAlsoLeads", nova.id, [research.id, design.id]);
  expect(saved.find((entry) => entry.id === research.id)!.alsoLedBy).toEqual([nova.id]);
  expect(saved.find((entry) => entry.id === design.id)!.alsoLedBy).toBeUndefined();
  expect((await app.extend(plan(roster.bot(nova.id)))).instructions).toContain("You are also in charge of the Research department (Orin, Wren)");
  expect((await app.extend(plan(roster.bot(orin.id)))).instructions).not.toContain("also in charge");
  await expect(call("setAlsoLeads", nova.id, [randomUUID()])).rejects.toThrow(/no longer exists/);
  expect((await call<Department[]>("setAlsoLeads", nova.id, [])).every((entry) => !entry.alsoLedBy)).toBe(true);
  await call("setAlsoLeads", nova.id, [research.id]);
  await roster.removeBot(nova.id);
  expect((await call<Department[]>("list")).every((entry) => !entry.alsoLedBy)).toBe(true);
});
