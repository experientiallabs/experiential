import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CREW_MEMBERS_CHANGED, type ConnectorSelection, type Conversation } from "../shared.js";
import { CrewRosterStore, type CrewHost } from "./crew.js";
import { agentName, botInstructions, channelAgents, channelInstructions, mentions } from "./crew-prompts.js";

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
    expect(saved.version).toBe(5);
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
    expect(store.roster().bots[0]).toMatchObject({ paused: false, archivedAt: null, threads: [], settings: { threadLimit: null, approval: { level: "ask", allowlist: [] } } });
    expect(JSON.parse(await readFile(join(root, "roster.json"), "utf8")).version).toBe(5);
    await writeFile(join(root, "roster.json"), JSON.stringify({ version: 99, bots: [], channels: [] }));
    await expect(new CrewRosterStore(root, host).load()).rejects.toThrow(/newer version/);
  });

  it("refuses a duplicate name, an unknown color, a channel without members, and a folder change", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    await expect(store.saveBot(null, bot("nova"))).rejects.toThrow(/Nova already uses this name/);
    await expect(store.saveBot(null, { ...bot("Lin"), color: "magenta" })).rejects.toThrow(/Choose one of the bot colors/);
    await expect(store.saveChannel(null, { name: "Solo", leadId: nova.id, memberIds: [] })).rejects.toThrow(/at least one member/);
    const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id] });
    await expect(store.saveChannel(channel.id, { ...channel, folder: { kind: "project", path: "/tmp" } })).rejects.toThrow(/Room settings/);
    expect(conversations.size).toBe(3);
  });

  it("keeps a cloud bot out of channels and out of the Chief of Staff's local teammates", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const owl = await store.saveBot(null, bot("Owl"));
    await store.setExtension({ kind: "bot", id: owl.id }, "cloud", { agentId: "agent-1" });
    await expect(store.saveChannel(null, { name: "Night", leadId: nova.id, memberIds: [owl.id] })).rejects.toThrow(/Owl runs in the cloud and cannot be in a channel yet/);
    await expect(store.saveChannel(null, { name: "Night", leadId: owl.id, memberIds: [nova.id] })).rejects.toThrow(/Owl runs in the cloud/);
    const orin = await store.saveBot(null, bot("Orin"));
    await store.setChief(nova.id);
    expect(store.plan({ kind: "bot", id: nova.id }, "hi").teammates.map((entry) => entry.id)).toEqual([orin.id]);
  });

  it("refuses a channel save whose members changed since the editor opened, and saves against the current ones", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    const wren = await store.saveBot(null, bot("Wren"));
    const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id] });
    const opened = { leadId: channel.leadId, memberIds: [...channel.memberIds] };
    await store.saveChannel(channel.id, { ...channel, memberIds: [orin.id, wren.id] });
    await expect(store.saveChannel(channel.id, { ...channel, name: "Launch 2", expected: opened })).rejects.toThrow(CREW_MEMBERS_CHANGED);
    expect(store.roster().channels[0]).toMatchObject({ name: "Launch", memberIds: [orin.id, wren.id] });
    const saved = await store.saveChannel(channel.id, { ...channel, name: "Launch 2", memberIds: [wren.id, orin.id], expected: { leadId: nova.id, memberIds: [wren.id, orin.id] } });
    expect(saved).toMatchObject({ name: "Launch 2" });
    expect(saved).not.toHaveProperty("expected");
  });

  it("sends a direct message as the bot, and a channel message as its responder with the others as agents", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin", "experiential-small"));
    await store.setConnectors(orin.id, ["slack"]);
    await store.send({ kind: "bot", id: nova.id }, "Hi");
    expect(host.send).toHaveBeenLastCalledWith(nova.conversationId, "Hi", "experiential-large", undefined, { instructions: botInstructions(nova), reasoningEffort: null, fallbackModels: [] });
    const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id], instructions: "Ship in March." });
    await store.send({ kind: "channel", id: channel.id }, "Plan the launch");
    expect(host.send).toHaveBeenLastCalledWith(channel.conversationId, "Plan the launch", "experiential-large", undefined,
      { instructions: channelInstructions(channel, nova, [orin]), agents: channelAgents(channel, [orin], nova), reasoningEffort: null, fallbackModels: [] });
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

  it("keeps one connector call time limit, 10 minutes by default, from 1 to 60 (N-614)", async () => {
    const store = new CrewRosterStore(root, host);
    expect(store.settings().connectorCallMinutes).toBe(10);
    expect((await store.saveSettings({ connectorCallMinutes: 45 })).connectorCallMinutes).toBe(45);
    await expect(store.saveSettings({ connectorCallMinutes: 61 })).rejects.toThrow(/1 to 60/);
    await expect(store.saveSettings({ connectorCallMinutes: 0 })).rejects.toThrow(/1 to 60/);
  });

  it("withholds the tools a feature withholds from a teammate, by its own settings", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    const wren = await store.saveBot(null, bot("Wren"));
    store.hooks = { extend: async () => ({ teammateExcludedTools: { [orin.id]: ["team_files_write"] } }), removed: async () => {} };
    const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id, wren.id] });
    await store.send({ kind: "channel", id: channel.id }, "Plan");
    const agents = host.send.mock.lastCall![4].agents as { name: string; excludeTools?: string[] }[];
    expect(agents.find((agent) => agent.name === agentName(orin))?.excludeTools).toEqual(["team_files_write"]);
    expect(agents.find((agent) => agent.name === agentName(wren))?.excludeTools).toBeUndefined();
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
    expect(store.roster().bots.map((entry) => entry.id)).toEqual([nova.id]);
    await store.flushRemovals();
    expect(removed).toHaveBeenCalledWith("bot", expect.objectContaining({ id: orin.id }));
    expect(host.deleteConversation).toHaveBeenCalledWith(orin.conversationId);
    expect(store.roster().channels).toEqual([{ ...channel, memberIds: [] }]);
    host.confirm = async () => false;
    expect(await store.removeChannel(channel.id)).toBe(false);
    expect(store.roster().channels).toHaveLength(1);
  });

  it("brings a removed bot back with its conversations and channels until the undo window closes", async () => {
    vi.useFakeTimers();
    try {
      const store = new CrewRosterStore(root, host);
      const nova = await store.saveBot(null, bot("Nova"));
      const orin = await store.saveBot(null, bot("Orin"));
      const wren = await store.saveBot(null, bot("Wren"));
      const channel = await store.saveChannel(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id, wren.id] });
      const thread = await store.newThread(orin.id);
      await store.removeBot(orin.id);
      expect(JSON.parse(await readFile(join(root, "removed.json"), "utf8"))).toEqual([orin.conversationId, thread.thread]);
      expect(await store.restoreBot(orin.id)).toBe(true);
      expect(store.roster().bots.map((entry) => entry.name)).toEqual(["Nova", "Orin", "Wren"]);
      expect(store.roster().channels[0]?.memberIds).toEqual([orin.id, wren.id]);
      expect(host.deleteConversation).not.toHaveBeenCalled();
      await store.removeBot(orin.id);
      await vi.advanceTimersByTimeAsync(6000);
      expect(await store.restoreBot(orin.id)).toBe(false);
      expect(host.deleteConversation).toHaveBeenCalledWith(orin.conversationId);
      expect(host.deleteConversation).toHaveBeenCalledWith(thread.thread);
      expect(channel.memberIds).toHaveLength(2);
    } finally { vi.useRealTimers(); }
  });

  it("finishes a removal the app closed before finishing", async () => {
    const store = new CrewRosterStore(root, host);
    const orin = await store.saveBot(null, bot("Orin"));
    await store.removeBot(orin.id);
    const reopened = new CrewRosterStore(root, host);
    await reopened.load();
    expect(host.deleteConversation).toHaveBeenCalledWith(orin.conversationId);
    expect(reopened.roster().bots).toEqual([]);
  });

  it("migrates a version 2 roster with pinned records first, as the sidebar showed them", async () => {
    const [a, b, c, d] = Array.from({ length: 4 }, () => randomUUID()) as [string, string, string, string];
    const v2bot = (id: string, name: string, conversationId: string, pinned: boolean) => ({ id, name, role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" },
      pinned, hidden: false, unread: false, conversationId, createdAt: 1, extensions: {} });
    await writeFile(join(root, "roster.json"), JSON.stringify({ version: 2, bots: [v2bot(a, "Nova", c, false), v2bot(b, "Orin", d, true)], channels: [] }));
    const store = new CrewRosterStore(root, host);
    await store.load();
    expect(store.roster().bots.map((entry) => entry.name)).toEqual(["Orin", "Nova"]);
    expect(store.settings().rules).toBe("");
  });

  it("orders, archives, pauses and patches bots, and keeps threads", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    await store.move({ kind: "bot", id: orin.id, target: nova.id, edge: "before" });
    expect(store.roster().bots.map((entry) => entry.name)).toEqual(["Orin", "Nova"]);
    await store.archiveBot(orin.id, true);
    await expect(store.send({ kind: "bot", id: orin.id }, "hi")).rejects.toThrow(/archived/);
    await store.archiveBot(orin.id, false);
    await store.pauseAll(true);
    expect(store.roster().bots.every((entry) => entry.paused)).toBe(true);
    await store.setFlags({ kind: "bot", id: nova.id }, { paused: false, unread: true });
    expect(store.bot(nova.id)).toMatchObject({ paused: false, unread: true });
    const patched = await store.patchBot(nova.id, { role: "Engineer", settings: { reasoningEffort: "high", fallbackModels: ["experiential-small"], threadLimit: 2, replyStyle: "brief", approval: { level: "full" } } });
    expect(patched).toMatchObject({ name: "Nova", role: "Engineer", settings: { reasoningEffort: "high", threadLimit: 2, approval: { level: "full", allowlist: [] } } });
    // A partial approval change keeps the other half; a bad level or entry is refused.
    expect((await store.patchBot(nova.id, { settings: { approval: { allowlist: [" npm   test "] } } })).settings.approval).toEqual({ level: "full", allowlist: ["npm test"] });
    await expect(store.patchBot(nova.id, { settings: { approval: { level: "allow" } } })).rejects.toThrow(/asks before/);
    await expect(store.patchBot(nova.id, { settings: { approval: "full" } })).rejects.toThrow(/asks before/);
    await expect(store.patchBot(nova.id, { settings: { threadLimit: 17 } })).rejects.toThrow(/1 to 16/);
    await store.saveSettings({ rules: "Answer in English." });
    await store.send({ kind: "bot", id: nova.id }, "Hi");
    expect(host.send.mock.lastCall![4]).toMatchObject({ reasoningEffort: "high", fallbackModels: ["experiential-small"] });
    expect(host.send.mock.lastCall![4].instructions).toContain("Answer in English.");
    expect(host.send.mock.lastCall![4].instructions).toContain("Keep replies brief");
    expect(store.approver(nova.conversationId)?.id).toBe(nova.id);
    const thread = await store.newThread(nova.id);
    expect(store.chatFor(thread.thread!)).toEqual(thread);
    // A bot's threads use its approval level too.
    expect(store.approver(thread.thread!)?.settings.approval.level).toBe("full");
    await store.send(thread, "Second thread");
    expect(host.send.mock.lastCall![0]).toBe(thread.thread);
    await store.renameThread(thread, "Taxes");
    expect(conversations.get(thread.thread!)?.title).toBe("Taxes");
    await store.setMainThread(thread);
    expect(store.bot(nova.id)).toMatchObject({ conversationId: thread.thread, threads: [nova.conversationId] });
    await expect(store.deleteThread({ kind: "bot", id: nova.id, thread: thread.thread })).rejects.toThrow(/another main thread/);
    expect(await store.deleteThread({ kind: "bot", id: nova.id, thread: nova.conversationId })).toBe(true);
    expect(store.bot(nova.id).threads).toEqual([]);
    const reopened = new CrewRosterStore(root, host);
    await reopened.load();
    expect(reopened.roster()).toEqual(store.roster());
  });
  it("clears an archived Chief of Staff, refuses archiving the last active bot, and tells the window of every roster change", async () => {
    const changed = vi.fn();
    const store = new CrewRosterStore(root, { ...host, changed });
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    const team = await store.saveChannel(null, { name: "Team", leadId: nova.id, memberIds: [orin.id] });
    // Creating and removing from any caller (the CLI and MCP use these) reaches the window.
    expect(changed).toHaveBeenCalledTimes(3);
    await store.setChief(orin.id);
    await store.archiveBot(orin.id, true);
    expect(store.settings().chiefId).toBeNull();
    await expect(store.archiveBot(nova.id, true)).rejects.toThrow(/leads “Team”/);
    await store.removeChannel(team.id, true);
    await expect(store.archiveBot(nova.id, true)).rejects.toThrow(/only active bot/);
    await store.archiveBot(orin.id, false);
    await store.archiveBot(nova.id, true);
    const removals = changed.mock.calls.length;
    await store.removeBot(orin.id);
    expect(changed.mock.calls.length).toBeGreaterThan(removals);
  });

  it("gives a released member what it missed on its next turn, even a channel round's turn, and only once", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    const team = await store.saveChannel(null, { name: "Team", leadId: nova.id, memberIds: [orin.id] });
    const replays: Record<string, string | null> = { [orin.id]: "You were stopped (held). FRIDAY" };
    store.holding = { directive: () => {}, held: () => new Set(), replay: (_channel, id) => { const text = replays[id] ?? null; replays[id] = null; return text; } };
    await store.runTurn({ channelId: team.id, speakerId: orin.id, prompt: "go", instructions: "Round instructions." });
    expect(host.send.mock.lastCall![4].instructions).toContain("Round instructions.");
    expect(host.send.mock.lastCall![4].instructions).toContain("You were stopped (held). FRIDAY");
    await store.runTurn({ channelId: team.id, speakerId: orin.id, prompt: "again", instructions: "Round instructions." });
    expect(host.send.mock.lastCall![4].instructions).not.toContain("You were stopped");
  });
  it("gives a new bot the new bot defaults for what its maker left out, and keeps what it gave", async () => {
    const store = new CrewRosterStore(root, host);
    await store.saveSettings({ ...store.settings(), botDefaults: { model: "experiential-small", reasoningEffort: "high", color: "rose", approval: { level: "edits", allowlist: ["npm test"] } } });
    const ivy = await store.saveBot(null, { name: "Ivy", role: "", personality: "", model: "" });
    expect(ivy).toMatchObject({ model: "experiential-small", color: "rose", settings: { reasoningEffort: "high", approval: { level: "edits", allowlist: ["npm test"] } } });
    const own = await store.saveBot(null, { ...bot("Own"), settings: { approval: { level: "ask" } } });
    expect(own).toMatchObject({ model: "experiential-large", color: "green", settings: { reasoningEffort: "high", approval: { level: "ask" } } });
    await expect(store.saveSettings({ ...store.settings(), botDefaults: { ...store.settings().botDefaults, approval: { level: "everything" } } })).rejects.toThrow(/asks before/);
  });
  it("refuses to delete a working bot (stop its work or archive it), but undoes the app's own work at once", async () => {
    const busy = new Set<string>();
    const store = new CrewRosterStore(root, { ...host, working: (id) => busy.has(id) });
    const nova = await store.saveBot(null, bot("Nova"));
    busy.add(nova.conversationId);
    await expect(store.removeBot(nova.id)).rejects.toThrow("Nova is working. Stop its work first, or archive it instead.");
    expect(store.roster().bots.map((entry) => entry.name)).toEqual(["Nova"]);
    busy.clear();
    expect(await store.removeBot(nova.id)).toBe(true);
  });
});
