import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ConnectorSelection, Conversation } from "../shared.js";
import { CrewRosterStore, type CrewHost } from "./crew.js";
import { botInstructions, teamAgents, teamInstructions } from "./crew-prompts.js";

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
      newConversation: async () => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors: [], temporary: true };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => { const found = conversations.get(id); if (!found) throw new Error("Unknown conversation or turn."); return found; },
      save: async () => {},
      setConnectors: async (id, connectors) => { const updated = { ...conversations.get(id)!, connectors }; conversations.set(id, updated); return updated; },
    },
    send: vi.fn(async (target: string) => conversations.get(target)!),
    deleteConversation: vi.fn(async (id: string) => { conversations.delete(id); }),
    connectedAccounts: async () => [github, slack],
    confirm: async () => true,
  };
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

const bot = (name: string, model = "experiential-large") => ({ name, role: `${name} role`, personality: `${name} is precise.`, model, color: "green" as const });

describe("Crew roster", () => {
  it("keeps bots and teams across restarts, each with its own titled conversation", async () => {
    const store = new CrewRosterStore(root, host);
    await store.load();
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin", "experiential-small"));
    const team = await store.saveTeam(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id, nova.id] });
    expect(team.memberIds).toEqual([orin.id]);
    expect(conversations.get(nova.conversationId)?.title).toBe("Nova");
    expect(conversations.get(team.conversationId)?.title).toBe("Launch");
    const reopened = new CrewRosterStore(root, host);
    await reopened.load();
    expect(reopened.roster()).toEqual(store.roster());
    expect(JSON.parse(await readFile(join(root, "roster.json"), "utf8")).bots).toHaveLength(2);
  });

  it("refuses a duplicate name, an unknown color and a team without teammates", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    await expect(store.saveBot(null, bot("nova"))).rejects.toThrow(/Nova already uses this name/);
    await expect(store.saveBot(null, { ...bot("Lin"), color: "teal" })).rejects.toThrow(/Choose one of the bot colors/);
    await expect(store.saveTeam(null, { name: "Solo", leadId: nova.id, memberIds: [] })).rejects.toThrow(/at least one teammate/);
    expect(conversations.size).toBe(1);
  });

  it("sends a direct message as the bot, and a team message as the lead with its teammates as agents", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin", "experiential-small"));
    await store.setConnectors(orin.id, ["slack"]);
    await store.send({ kind: "bot", id: nova.id }, "Hi");
    expect(host.send).toHaveBeenLastCalledWith(nova.conversationId, "Hi", "experiential-large", undefined, { instructions: botInstructions(nova) });
    const team = await store.saveTeam(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id] });
    await store.send({ kind: "team", id: team.id }, "Plan the launch");
    expect(host.send).toHaveBeenLastCalledWith(team.conversationId, "Plan the launch", "experiential-large", undefined,
      { instructions: teamInstructions(team, nova, [orin]), agents: teamAgents([orin]) });
    // The team chat lends the lead's run every member's accounts.
    expect(conversations.get(team.conversationId)?.connectors).toEqual([slack]);
    expect(teamAgents([orin])).toEqual([{ name: "orin", description: "Orin, Orin role", model: "experiential-small", systemPrompt: expect.stringContaining("Orin is precise.") }]);
    expect(teamInstructions(team, nova, [orin])).toContain('- orin: Orin, Orin role (model experiential-small)');
  });

  it("keeps a bot that leads a team, and removes a teammate from its teams", async () => {
    const store = new CrewRosterStore(root, host);
    const nova = await store.saveBot(null, bot("Nova"));
    const orin = await store.saveBot(null, bot("Orin"));
    const team = await store.saveTeam(null, { name: "Launch", leadId: nova.id, memberIds: [orin.id] });
    await expect(store.removeBot(nova.id)).rejects.toThrow(/Nova leads “Launch”/);
    expect(await store.removeBot(orin.id)).toBe(true);
    expect(host.deleteConversation).toHaveBeenCalledWith(orin.conversationId);
    expect(store.roster().teams).toEqual([{ ...team, memberIds: [] }]);
    host.confirm = async () => false;
    expect(await store.removeTeam(team.id)).toBe(false);
    expect(store.roster().teams).toHaveLength(1);
  });
});
