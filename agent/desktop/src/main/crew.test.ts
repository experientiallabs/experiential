import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ConnectorSelection, Conversation } from "../shared.js";
import { CrewRosterStore, type CrewHost } from "./crew.js";
import { botInstructions, channelAgents, channelInstructions, mentions } from "./crew-prompts.js";

let root: string;
let conversations: Map<string, Conversation>;
let host: CrewHost & { send: ReturnType<typeof vi.fn>; deleteConversation: ReturnType<typeof vi.fn> };
const github: ConnectorSelection = { id: "github", connectionId: "a1b2c3d4-0000-4000-8000-000000000001" };
const slack: ConnectorSelection = { id: "slack", connectionId: "a1b2c3d4-0000-4000-8000-000000000002" };

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-roster-"));
  conversations = new Map();
  host = {
    store: {
      newConversation: async (_project, connectors = []) => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors, temporary: true };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => { const found = conversations.get(id); if (!found) throw new Error("Unknown conversation or turn."); return found; },
      save: async () => {},
      setWorkspace: async (id, project) => { const updated = { ...conversations.get(id)!, workspace: project ?? "/private" }; conversations.set(id, updated); return updated; },
      setConnectors: async (id, connectors) => { const updated = { ...conversations.get(id)!, connectors }; conversations.set(id, updated); return updated; },
    },
    send: vi.fn(async (target: string) => {
      const conversation = conversations.get(target)!;
      conversation.runs.push(randomUUID());
      return conversation;
    }),
    deleteConversation: vi.fn(async (id: string) => { conversations.delete(id); }),
    connectedAccounts: async () => [github, slack],
    confirm: async () => true,
    copySkills: vi.fn(async () => {}),
  };
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

const bot = (name: string, model = "experiential-large") => ({ name, role: `${name} role`, personality: `${name} is precise.`, model, color: "green" as const });

describe("Crew roster", () => {
  it("keeps bots and channels across restarts, each with its own titled conversation", async () => {
    const store = new CrewRosterStore(root, host);
    await store.load();
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin", "experiential-small"));
    const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id, nova.id] });
    expect(channel).toMatchObject({ memberIds: [orin.id], instructions: "", folder: { kind: "private" }, responder: "lead", pinned: false, unread: false, extensions: {} });
    expect(nova).toMatchObject({ avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, extensions: {} });
    expect(conversations.get(nova.conversationId)?.title).toBe("Nova");
    expect(conversations.get(channel.conversationId)?.title).toBe("Launch");
    const reopened = new CrewRosterStore(root, host);
    await reopened.load();
    expect(reopened.roster()).toEqual(store.roster());
    const saved = JSON.parse(await readFile(join(root, "roster.json"), "utf8"));
    expect(saved.version).toBe(2);
    expect(saved.bots).toHaveLength(2);
  });

  it("migrates a version 1 roster of bots and teams to channels, and refuses a newer one", async () => {
    const [botId, otherId, teamId, a, b, c] = Array.from({ length: 6 }, () => randomUUID());
    const legacy = {
      bots: [{ id: botId, name: "Nova", role: "", personality: "", model: "m", color: "green", conversationId: a, createdAt: 1 },
        { id: otherId, name: "Orin", role: "", personality: "", model: "m", color: "blue", conversationId: b, createdAt: 2 }],
      teams: [{ id: teamId, name: "Launch", leadId: botId, memberIds: [otherId], conversationId: c, createdAt: 3 }],
    };
    await writeFile(join(root, "roster.json"), JSON.stringify(legacy));
    const store = new CrewRosterStore(root, host);
    await store.load();
    expect(store.roster().channels).toEqual([{ ...legacy.teams[0], instructions: "", folder: { kind: "private" }, responder: "lead", pinned: false, unread: false, extensions: {} }]);
    expect(store.roster().bots[0]).toMatchObject({ avatar: { kind: "initial" }, hidden: false, extensions: {} });
    expect(JSON.parse(await readFile(join(root, "roster.json"), "utf8")).version).toBe(2);
    await writeFile(join(root, "roster.json"), JSON.stringify({ version: 99, bots: [], channels: [] }));
    await expect(new CrewRosterStore(root, host).load()).rejects.toThrow(/newer version/);
  });

  it("refuses a duplicate name, an unknown color, a channel without members, and a folder change", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    await expect(store.saveBot(null, bot("nova"))).rejects.toThrow(/Nova already uses this name/);
    await expect(store.saveBot(null, { ...bot("Lin"), color: "teal" })).rejects.toThrow(/Choose one of the bot colors/);
    await expect(store.saveChannel(null, { name: "Solo", leadId: nova.id, memberIds: [] })).rejects.toThrow(/at least one member/);
    const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id] });
    await expect(store.saveChannel(channel.id, { ...channel, folder: { kind: "project", path: "/tmp" } })).rejects.toThrow(/keeps the folder/);
    expect(conversations.size).toBe(3);
  });

  it("sends a direct message as the bot, and a channel message as its responder with the others as agents", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin", "experiential-small"));
    await store.setConnectors(orin.id, ["slack"]);
    await store.send({ kind: "bot", id: nova.id }, "Hi");
    expect(host.send).toHaveBeenLastCalledWith(nova.conversationId, "Hi", "experiential-large", undefined, { instructions: botInstructions(nova) });
    const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id], instructions: "Ship in March." });
    await store.send({ kind: "channel", id: channel.id }, "Plan the launch");
    expect(host.send).toHaveBeenLastCalledWith(channel.conversationId, "Plan the launch", "experiential-large", undefined,
      { instructions: channelInstructions(channel, nova, [orin]), agents: channelAgents(channel, [orin], nova) });
    expect(channelInstructions(channel, nova, [orin])).toContain('You lead the channel "Launch"');
    expect(channelInstructions(channel, nova, [orin])).toContain("Ship in March.");
    // The channel lends the speaker's run every member's accounts.
    expect(conversations.get(channel.conversationId)?.connectors).toEqual([slack]);
    expect(channelAgents(channel, [orin])).toEqual([{ name: "orin", description: "Orin, Orin role", model: "experiential-small", systemPrompt: expect.stringContaining("Ship in March.") }]);
    const runs = conversations.get(channel.conversationId)!.runs;
    expect(store.speakers(channel.id)).toEqual({ [runs.at(-1)!]: nova.id });
  });

  it("lets a mentioned member answer, and an automatic channel keep whoever answered last", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin Gray", "experiential-small"));
    expect(mentions("@orin and @nova, look", [nova, orin])).toEqual([orin, nova]);
    expect(mentions("mail me at x@orin.com", [nova, orin])).toEqual([]);
    const lead = await store.saveChannel(null, { name: "Lead", leadId: nova.id, memberIds: [orin.id] });
    await store.send({ kind: "channel", id: lead.id }, "@orin find it");
    expect(host.send.mock.lastCall![2]).toBe("experiential-large");
    const auto = await store.saveChannel(null, { name: "Auto", leadId: nova.id, memberIds: [orin.id], responder: "auto" });
    await store.send({ kind: "channel", id: auto.id }, "@orin-gray find it");
    expect(host.send.mock.lastCall![2]).toBe("experiential-small");
    expect(host.send.mock.lastCall![4].instructions).toContain('You answer in the channel "Auto"');
    expect(host.send.mock.lastCall![4].agents.map((agent: { name: string }) => agent.name)).toEqual(["nova"]);
    await store.send({ kind: "channel", id: auto.id }, "and then?");
    expect(host.send.mock.lastCall![2]).toBe("experiential-small");
    await store.saveChannel(auto.id, { ...auto, responder: "mentioned" });
    await store.send({ kind: "channel", id: auto.id }, "and then?");
    expect(host.send.mock.lastCall![2]).toBe("experiential-large");
  });

  it("duplicates a bot with its connectors, skills and feature data, and keeps sidebar flags", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    await store.setConnectors(nova.id, ["github"]);
    await store.setExtension({ kind: "bot", id: nova.id }, "voice", { voice: "alloy" });
    const copy = await store.duplicateBot(nova.id);
    expect(copy).toMatchObject({ name: "Nova 2", role: nova.role, model: nova.model, extensions: { voice: { voice: "alloy" } } });
    expect(conversations.get(copy.conversationId)?.connectors).toEqual([github]);
    expect(host.copySkills).toHaveBeenCalledWith(nova.conversationId, copy.conversationId);
    expect((await store.duplicateBot(nova.id)).name).toBe("Nova 3");
    await store.setFlags({ kind: "bot", id: copy.id }, { pinned: true, hidden: true });
    await expect(store.setFlags({ kind: "channel", id: copy.id }, { hidden: true })).rejects.toThrow(/Only bots/);
    await store.replied(copy.conversationId);
    expect(store.roster().bots.find((entry) => entry.id === copy.id)).toMatchObject({ pinned: true, hidden: true, unread: true });
    await store.markRead({ kind: "bot", id: copy.id });
    expect(store.roster().bots.find((entry) => entry.id === copy.id)?.unread).toBe(false);
    await expect(store.setExtension({ kind: "bot", id: copy.id }, "voice", "x".repeat(300_000))).rejects.toThrow(/too large/);
    await store.migrateExtensions("voice", (value) => ({ ...(value as object), version: 2 }));
    expect(store.roster().bots[0]?.extensions.voice).toEqual({ voice: "alloy", version: 2 });
  });

  it("adds features' recalled context and teammate instructions to a channel run", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    store.hooks = { extend: async () => ({ context: "Recalled.", teammateInstructions: { [orin.id]: "Orin's memory." } }), removed: async () => {} };
    const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id] });
    await store.send({ kind: "channel", id: channel.id }, "Plan");
    const additions = host.send.mock.lastCall![4];
    expect(additions.context).toBe("Recalled.");
    expect(additions.agents[0].systemPrompt).toBe(`${channelAgents(channel, [orin], nova)[0]!.systemPrompt}\n\nOrin's memory.`);
  });

  it("moves a bot or a channel to another folder, never while it works", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    await store.setFolder({ kind: "bot", id: nova.id }, { kind: "project", path: "/work/site" });
    expect(conversations.get(nova.conversationId)?.workspace).toBe("/work/site");
    const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id] });
    await store.setFolder({ kind: "channel", id: channel.id }, { kind: "project", path: "/work/launch" });
    expect(store.roster().channels[0]?.folder).toEqual({ kind: "project", path: "/work/launch" });
    host.working = (id) => id === nova.conversationId;
    await expect(store.setFolder({ kind: "bot", id: nova.id }, { kind: "private" })).rejects.toThrow(/Nova is working/);
    delete host.working;
  });

  it("keeps a bot that leads a channel, and removes a member from its channels", async () => {
    const store = new CrewRosterStore(root, host);
    const removed = vi.fn(async () => {});
    store.hooks = { extend: async () => ({}), removed };
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id] });
    await expect(store.removeBot(nova.id)).rejects.toThrow(/Nova leads “Launch”/);
    expect(await store.removeBot(orin.id)).toBe(true);
    expect(removed).toHaveBeenCalledWith("bot", expect.objectContaining({ id: orin.id }));
    expect(host.deleteConversation).toHaveBeenCalledWith(orin.conversationId);
    expect(store.roster().channels).toEqual([{ ...channel, memberIds: [] }]);
    host.confirm = async () => false;
    expect(await store.removeChannel(channel.id)).toBe(false);
    expect(store.roster().channels).toHaveLength(1);
  });
});
