import { randomUUID } from "node:crypto";
import { mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { CONNECTOR_ID, crewColors, type ConnectorId, type ConnectorSelection, type Conversation, type CrewBot, type CrewBotDraft, type CrewChat, type CrewRoster, type CrewTeam, type CrewTeamDraft, type SkillRef } from "../shared.js";
import { agentName, botInstructions, teamAgents, teamInstructions } from "./crew-prompts.js";
import type { RunAdditions } from "./service.js";
import { checkedId, writeJson } from "./storage.js";

/** The most teammates a lead delegates to at once; the subagent tool runs at most eight tasks per call. */
export const MAX_TEAM_MEMBERS = 7;
const ID = /^[a-f\d]{8}-[a-f\d]{4}-[a-f\d]{4}-[a-f\d]{4}-[a-f\d]{12}$/;

/** The parts of the app the roster drives. Injected so the roster can be tested without Electron. */
export interface CrewHost {
  store: {
    newConversation(project?: string, connectors?: ConnectorSelection[]): Promise<Conversation>;
    get(id: string): Conversation;
    save(): Promise<void>;
    setConnectors(id: string, connectors: ConnectorSelection[]): Promise<Conversation>;
  };
  send(target: string, prompt: string, model: string, skill: SkillRef | undefined, additions: RunAdditions): Promise<Conversation>;
  deleteConversation(id: string): Promise<void>;
  connectedAccounts(): Promise<ConnectorSelection[]>;
  confirm(message: string, detail: string, action: string): Promise<boolean>;
}

function text(value: unknown, limit: number, label: string, required = true): string {
  if (typeof value !== "string" || value.length > limit || value.includes("\0") || (required && !value.trim())) {
    throw new Error(required ? `${label} must contain between 1 and ${limit.toLocaleString()} characters.` : `${label} must be at most ${limit.toLocaleString()} characters.`);
  }
  return value.trim();
}

function checkedBot(value: unknown): CrewBotDraft {
  const draft = (value ?? {}) as Partial<CrewBotDraft>;
  const color = draft.color;
  if (!crewColors.includes(color as CrewBot["color"])) throw new Error("Choose one of the bot colors.");
  return {
    name: text(draft.name, 40, "Name"),
    role: text(draft.role ?? "", 80, "Role", false),
    personality: text(draft.personality ?? "", 4000, "Personality", false),
    model: text(draft.model, 512, "Model"),
    color: color as CrewBot["color"],
  };
}

function isBot(value: unknown): value is CrewBot {
  const bot = value as CrewBot;
  return !!bot && ID.test(bot.id) && ID.test(bot.conversationId) && Number.isFinite(bot.createdAt) && (() => { try { checkedBot(bot); return true; } catch { return false; } })();
}

function isTeam(value: unknown): value is CrewTeam {
  const team = value as CrewTeam;
  return !!team && ID.test(team.id) && ID.test(team.conversationId) && ID.test(team.leadId) && Number.isFinite(team.createdAt)
    && typeof team.name === "string" && !!team.name.trim() && team.name.length <= 60
    && Array.isArray(team.memberIds) && team.memberIds.length <= MAX_TEAM_MEMBERS && team.memberIds.every((id) => typeof id === "string" && ID.test(id));
}

/** The bots and teams of the Crew variant, saved in one owner-only file beside the conversations. */
export class CrewRosterStore {
  private bots: CrewBot[] = [];
  private teams: CrewTeam[] = [];
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly root: string, private readonly host: CrewHost) {}

  async load(): Promise<void> {
    await mkdir(this.root, { recursive: true, mode: 0o700 });
    try {
      const saved = JSON.parse(await readFile(join(this.root, "roster.json"), "utf8")) as Partial<CrewRoster>;
      if (!Array.isArray(saved.bots) || !Array.isArray(saved.teams) || !saved.bots.every(isBot) || !saved.teams.every(isTeam)) throw new Error("The Crew roster file is damaged. Move it aside to start a new roster.");
      this.bots = saved.bots;
      this.teams = saved.teams;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
  }

  roster(): CrewRoster {
    return { bots: this.bots.map((bot) => ({ ...bot })), teams: this.teams.map((team) => ({ ...team, memberIds: [...team.memberIds] })) };
  }

  /** One change at a time, each saved before the next starts. */
  private change<T>(action: () => Promise<T>): Promise<T> {
    const result = this.writing.then(action);
    this.writing = result.catch(() => {});
    return result;
  }
  private async persist(bots: CrewBot[], teams: CrewTeam[]): Promise<void> {
    await writeJson(join(this.root, "roster.json"), { bots, teams } satisfies CrewRoster);
    this.bots = bots;
    this.teams = teams;
  }
  private bot(id: string): CrewBot {
    const bot = this.bots.find((entry) => entry.id === id);
    if (!bot) throw new Error("This bot no longer exists.");
    return bot;
  }
  private team(id: string): CrewTeam {
    const team = this.teams.find((entry) => entry.id === id);
    if (!team) throw new Error("This team no longer exists.");
    return team;
  }
  /** A conversation titled for the bot or team, so tool approvals name who asked. */
  private async titled(conversationId: string, title: string): Promise<void> {
    const conversation = this.host.store.get(conversationId);
    if (conversation.title === title) return;
    conversation.title = title;
    await this.host.store.save();
  }

  saveBot(id: string | null, value: unknown): Promise<CrewBot> {
    return this.change(async () => {
      const draft = checkedBot(value);
      const clash = this.bots.find((bot) => bot.id !== id && agentName(bot) === agentName(draft));
      if (clash) throw new Error(`${clash.name} already uses this name. Choose another name.`);
      if (id !== null) {
        const updated: CrewBot = { ...this.bot(checkedId(id)), ...draft };
        await this.persist(this.bots.map((bot) => bot.id === updated.id ? updated : bot), this.teams);
        await this.titled(updated.conversationId, updated.name);
        return { ...updated };
      }
      const conversation = await this.host.store.newConversation(undefined, []);
      const bot: CrewBot = { id: randomUUID(), ...draft, conversationId: conversation.id, createdAt: Date.now() };
      try {
        await this.titled(conversation.id, bot.name);
        await this.persist([...this.bots, bot], this.teams);
      } catch (error) {
        await this.host.deleteConversation(conversation.id).catch(() => {});
        throw error;
      }
      return { ...bot };
    });
  }

  removeBot(id: string): Promise<boolean> {
    return this.change(async () => {
      const bot = this.bot(checkedId(id));
      const leads = this.teams.filter((team) => team.leadId === bot.id);
      if (leads.length) throw new Error(`${bot.name} leads ${leads.map((team) => `“${team.name}”`).join(", ")}. Choose another lead or remove the team first.`);
      if (!await this.host.confirm(`Remove ${bot.name}?`, "This permanently deletes the bot, its conversation, its skills and the files in its folder.", "Remove bot")) return false;
      await this.host.deleteConversation(bot.conversationId);
      await this.persist(this.bots.filter((entry) => entry.id !== bot.id),
        this.teams.map((team) => ({ ...team, memberIds: team.memberIds.filter((member) => member !== bot.id) })));
      return true;
    });
  }

  private checkedTeam(value: unknown): CrewTeamDraft {
    const draft = (value ?? {}) as Partial<CrewTeamDraft>;
    const name = text(draft.name, 60, "Team name");
    const leadId = this.bot(checkedId(draft.leadId)).id;
    if (!Array.isArray(draft.memberIds)) throw new Error("Choose the team's members.");
    const memberIds = [...new Set(draft.memberIds.map((member) => this.bot(checkedId(member)).id))].filter((member) => member !== leadId);
    if (!memberIds.length) throw new Error("Add at least one teammate besides the lead.");
    if (memberIds.length > MAX_TEAM_MEMBERS) throw new Error(`A team has at most ${MAX_TEAM_MEMBERS} members besides its lead.`);
    return { name, leadId, memberIds };
  }

  saveTeam(id: string | null, value: unknown): Promise<CrewTeam> {
    return this.change(async () => {
      const draft = this.checkedTeam(value);
      if (id !== null) {
        const updated: CrewTeam = { ...this.team(checkedId(id)), ...draft };
        await this.persist(this.bots, this.teams.map((team) => team.id === updated.id ? updated : team));
        await this.titled(updated.conversationId, updated.name);
        return { ...updated, memberIds: [...updated.memberIds] };
      }
      const conversation = await this.host.store.newConversation(undefined, []);
      const team: CrewTeam = { id: randomUUID(), ...draft, conversationId: conversation.id, createdAt: Date.now() };
      try {
        await this.titled(conversation.id, team.name);
        await this.persist(this.bots, [...this.teams, team]);
      } catch (error) {
        await this.host.deleteConversation(conversation.id).catch(() => {});
        throw error;
      }
      return { ...team, memberIds: [...team.memberIds] };
    });
  }

  removeTeam(id: string): Promise<boolean> {
    return this.change(async () => {
      const team = this.team(checkedId(id));
      if (!await this.host.confirm(`Remove the team “${team.name}”?`, "This deletes the team's group chat and its folder. Its bots and their own conversations are kept.", "Remove team")) return false;
      await this.host.deleteConversation(team.conversationId);
      await this.persist(this.bots, this.teams.filter((entry) => entry.id !== team.id));
      return true;
    });
  }

  /** The connected accounts whose tools this bot may use, by connector. */
  async setConnectors(botId: string, ids: unknown): Promise<Conversation> {
    const bot = this.bot(checkedId(botId));
    if (!Array.isArray(ids) || !ids.every((id) => typeof id === "string" && CONNECTOR_ID.test(id))) throw new Error("Unknown connector.");
    const accounts = await this.host.connectedAccounts();
    return this.host.store.setConnectors(bot.conversationId, accounts.filter((account) => ids.includes(account.id)));
  }

  async send(chat: CrewChat, prompt: string, skill?: SkillRef): Promise<Conversation> {
    if (chat?.kind === "bot") {
      const bot = this.bot(checkedId(chat.id));
      return this.host.send(bot.conversationId, prompt, bot.model, skill, { instructions: botInstructions(bot) });
    }
    if (chat?.kind !== "team") throw new Error("Choose a bot or a team.");
    const team = this.team(checkedId(chat.id));
    const lead = this.bot(team.leadId);
    const members = team.memberIds.flatMap((id) => this.bots.filter((bot) => bot.id === id));
    // The lead's run lends its tools to its teammates, so the team chat gets every member's accounts.
    const chosen = new Map<ConnectorId, ConnectorSelection>();
    for (const bot of [lead, ...members]) for (const account of this.host.store.get(bot.conversationId).connectors ?? []) chosen.set(account.id, account);
    await this.host.store.setConnectors(team.conversationId, [...chosen.values()]);
    return this.host.send(team.conversationId, prompt, lead.model, skill, { instructions: teamInstructions(team, lead, members), agents: teamAgents(members) });
  }
}
