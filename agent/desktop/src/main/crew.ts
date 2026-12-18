import { randomUUID } from "node:crypto";
import { mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { CONNECTOR_ID, CREW_FEATURE_ID, crewResponders, type ConnectorId, type ConnectorSelection, type Conversation, type CrewBot, type CrewChannel, type CrewChat, type CrewChatKind, type CrewFlags, type CrewFolder, type CrewRoster, type SkillRef } from "../shared.js";
import { agentName, botInstructions, channelAgents, channelInstructions, channelSpeaker } from "./crew-prompts.js";
import { checkedBot, checkedFolder, ID, isExtensions, MAX_CHANNEL_MEMBERS, migrateRoster, ROSTER_VERSION, text } from "./crew-roster.js";
import type { RunAdditions } from "./service.js";
import { checkedId, writeJson } from "./storage.js";

export { MAX_CHANNEL_MEMBERS };

/** One Crew message about to run: who answers, where, and for which bot or channel. */
export interface CrewRunPlan {
  chat: CrewChat;
  conversationId: string;
  prompt: string;
  /** The bot that answers: the bot itself, or the channel member its responder rule chose. */
  speaker: CrewBot;
  channel?: CrewChannel;
  /** The bots the speaker may delegate to. */
  teammates: CrewBot[];
  /** The skill the message runs, when the person chose one. */
  skill?: SkillRef;
  /** Who started the run: a person in the app, or a feature (a trigger or schedule). */
  origin?: "person" | "feature";
}

/** Per-message choices of a Crew send. */
export interface CrewSendOptions {
  /** Paths relative to the conversation's working folder. */
  attachments?: string[];
  /** A gateway model id that answers instead of the bot's own. */
  model?: string;
  /** A fork of the chat's conversation to send in, instead of the conversation itself. */
  conversationId?: string;
  /** Who started the run: a person in the app (the default), or a feature (a trigger or schedule). */
  origin?: "person" | "feature";
}

/** One member's turn in a channel, started by the feature that runs the channel's rounds. */
export interface CrewTurnRequest {
  channelId: string;
  speakerId: string;
  prompt: string;
  /** The member's standing instructions for this turn. */
  instructions: string;
  /** Lets the member hand work to the other members through the subagent tool. */
  delegate?: boolean;
  skill?: SkillRef;
  /** One of the channel's threads (a conversation the feature keeps); the channel's own when absent. */
  conversationId?: string;
}

/** The parts of the app the roster drives. Injected so the roster can be tested without Electron. */
export interface CrewHost {
  store: {
    newConversation(project?: string, connectors?: ConnectorSelection[]): Promise<Conversation>;
    get(id: string): Conversation;
    save(): Promise<void>;
    setConnectors(id: string, connectors: ConnectorSelection[]): Promise<Conversation>;
    /** Points a conversation at a project folder, or back at its private folder (null). */
    setWorkspace?(id: string, project: string | null): Promise<Conversation>;
  };
  /** Whether a conversation is running or waiting for a run slot. */
  working?(conversationId: string): boolean;
  send(target: string, prompt: string, model: string, skill: SkillRef | undefined, additions: RunAdditions): Promise<Conversation>;
  deleteConversation(id: string): Promise<void>;
  connectedAccounts(): Promise<ConnectorSelection[]>;
  confirm(message: string, detail: string, action: string): Promise<boolean>;
  /** Copies one conversation's chat skills to another (a duplicated bot keeps its skills). */
  copySkills?(from: string, to: string): Promise<void>;
  /** The roster changed outside a renderer request: a reply arrived, or a feature saved its data. */
  changed?(): void;
}

/** What Crew features add around the roster; set once by the feature host. */
export interface CrewHooks {
  /** Instructions, recalled context, teammate instructions (by bot id) and tools features add to one run. */
  extend(plan: CrewRunPlan): Promise<RunAdditions & { teammateInstructions?: Record<string, string> }>;
  removed(kind: CrewChatKind, record: CrewBot | CrewChannel): Promise<void>;
  /** True when a feature keeps this message instead of running it now (a paused bot, for example). */
  hold?(plan: CrewRunPlan): Promise<boolean>;
  /** Takes a channel message instead of the default single run (a feature that runs rounds); false leaves it to the roster. */
  dispatch?(channel: CrewChannel, prompt: string, skill?: SkillRef, thread?: string): Promise<boolean>;
  /** The bot or channel a conversation the roster does not list belongs to (a channel's thread). */
  owner?(conversationId: string): CrewChat | null;
}

const copy = <T extends CrewBot | CrewChannel>(record: T): T => structuredClone(record);

/** The bots and channels of the Crew variant, saved in one owner-only file beside the conversations. */
export class CrewRosterStore {
  private bots: CrewBot[] = [];
  private channels: CrewChannel[] = [];
  /** Which bot answered each channel run: conversation id, then run id. */
  private speakerLog: Record<string, Record<string, string>> = {};
  private writing: Promise<unknown> = Promise.resolve();
  hooks: CrewHooks | null = null;
  constructor(readonly root: string, private readonly host: CrewHost) {}

  async load(): Promise<void> {
    await mkdir(this.root, { recursive: true, mode: 0o700 });
    let saved: unknown;
    try { saved = JSON.parse(await readFile(join(this.root, "roster.json"), "utf8")); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
      throw error instanceof SyntaxError ? new Error("The Crew roster file is damaged. Move it aside to start a new roster.") : error;
    }
    const roster = migrateRoster(saved);
    this.bots = roster.bots;
    this.channels = roster.channels;
    if ((saved as { version?: unknown }).version !== ROSTER_VERSION) await this.persist(this.bots, this.channels);
    try {
      const log = JSON.parse(await readFile(join(this.root, "speakers.json"), "utf8")) as unknown;
      if (log && typeof log === "object" && !Array.isArray(log)) this.speakerLog = log as typeof this.speakerLog;
    } catch { /* A missing or damaged log only loses who answered older channel messages. */ }
  }

  roster(): CrewRoster {
    return { bots: this.bots.map(copy), channels: this.channels.map(copy) };
  }
  /** The bot or channel whose conversation this is. */
  chatFor(conversationId: string): CrewChat | null {
    const bot = this.bots.find((entry) => entry.conversationId === conversationId);
    if (bot) return { kind: "bot", id: bot.id };
    const channel = this.channels.find((entry) => entry.conversationId === conversationId);
    if (channel) return { kind: "channel", id: channel.id };
    // A channel's other threads belong to the feature that keeps them.
    return this.hooks?.owner?.(conversationId) ?? null;
  }

  /** One change at a time, each saved before the next starts. */
  private change<T>(action: () => Promise<T>): Promise<T> {
    const result = this.writing.then(action);
    this.writing = result.catch(() => {});
    return result;
  }
  private async persist(bots: CrewBot[], channels: CrewChannel[]): Promise<void> {
    await writeJson(join(this.root, "roster.json"), { version: ROSTER_VERSION, bots, channels });
    this.bots = bots;
    this.channels = channels;
  }
  bot(id: string): CrewBot {
    const bot = this.bots.find((entry) => entry.id === id);
    if (!bot) throw new Error("This bot no longer exists.");
    return bot;
  }
  channel(id: string): CrewChannel {
    const channel = this.channels.find((entry) => entry.id === id);
    if (!channel) throw new Error("This channel no longer exists.");
    return channel;
  }
  /** Replaces one bot or channel, saved. */
  private update(chat: CrewChat, change: (record: CrewBot & CrewChannel) => void): Promise<void> {
    return this.change(async () => {
      const id = checkedId(chat?.id);
      if (chat.kind === "bot") {
        const next = copy(this.bot(id));
        change(next as CrewBot & CrewChannel);
        await this.persist(this.bots.map((bot) => bot.id === id ? next : bot), this.channels);
      } else if (chat?.kind === "channel") {
        const next = copy(this.channel(id));
        change(next as CrewBot & CrewChannel);
        await this.persist(this.bots, this.channels.map((channel) => channel.id === id ? next : channel));
      } else throw new Error("Choose a bot or a channel.");
    });
  }
  /** A conversation titled for the bot or channel, so tool approvals name who asked. */
  private async titled(conversationId: string, title: string): Promise<void> {
    const conversation = this.host.store.get(conversationId);
    if (conversation.title === title) return;
    conversation.title = title;
    await this.host.store.save();
  }
  private async createBot(draft: ReturnType<typeof checkedBot>, extensions: CrewBot["extensions"], from?: CrewBot): Promise<CrewBot> {
    const clash = this.bots.find((bot) => agentName(bot) === agentName(draft));
    if (clash) throw new Error(`${clash.name} already uses this name. Choose another name.`);
    const connectors = from ? this.host.store.get(from.conversationId).connectors ?? [] : [];
    const conversation = await this.host.store.newConversation(undefined, connectors);
    const bot: CrewBot = { id: randomUUID(), ...draft, pinned: false, hidden: false, unread: false, conversationId: conversation.id, createdAt: Date.now(), extensions };
    try {
      await this.titled(conversation.id, bot.name);
      if (from) await this.host.copySkills?.(from.conversationId, conversation.id);
      await this.persist([...this.bots, bot], this.channels);
    } catch (error) {
      await this.host.deleteConversation(conversation.id).catch(() => {});
      throw error;
    }
    return copy(bot);
  }

  saveBot(id: string | null, value: unknown): Promise<CrewBot> {
    return this.change(async () => {
      const draft = checkedBot(value);
      if (id === null) return this.createBot(draft, {});
      const current = this.bot(checkedId(id));
      const clash = this.bots.find((bot) => bot.id !== current.id && agentName(bot) === agentName(draft));
      if (clash) throw new Error(`${clash.name} already uses this name. Choose another name.`);
      // A draft without a picture keeps the bot's own.
      const updated: CrewBot = { ...current, ...draft, avatar: (value as { avatar?: unknown }).avatar === undefined ? current.avatar : draft.avatar };
      await this.persist(this.bots.map((bot) => bot.id === updated.id ? updated : bot), this.channels);
      await this.titled(updated.conversationId, updated.name);
      return copy(updated);
    });
  }

  /** A new bot with the same profile, skills, connectors and feature data, named "<name> 2" (or the next free number). */
  duplicateBot(id: string): Promise<CrewBot> {
    return this.change(async () => {
      const source = this.bot(checkedId(id));
      const base = source.name.replace(/ \d+$/, "").slice(0, 36);
      let number = 2;
      while (this.bots.some((bot) => agentName(bot) === agentName({ name: `${base} ${number}` }))) number += 1;
      const { name: _name, role, personality, model, color, avatar } = source;
      return this.createBot({ name: `${base} ${number}`, role, personality, model, color, avatar }, structuredClone(source.extensions), source);
    });
  }

  /** Removes a bot. `confirmed` skips the question, for undoing what the app itself just created (an import). */
  async removeBot(id: string, confirmed = false): Promise<boolean> {
    // Features hear of a removal after the roster saved it, so their hooks may change the roster too.
    const removed = await this.change(async () => {
      const bot = this.bot(checkedId(id));
      const leads = this.channels.filter((channel) => channel.leadId === bot.id);
      if (leads.length) throw new Error(`${bot.name} leads ${leads.map((channel) => `“${channel.name}”`).join(", ")}. Choose another lead or remove the channel first.`);
      if (!confirmed && !await this.host.confirm(`Remove ${bot.name}?`, "This permanently deletes the bot, its conversation, its skills and the files in its folder.", "Remove bot")) return false;
      await this.host.deleteConversation(bot.conversationId);
      await this.persist(this.bots.filter((entry) => entry.id !== bot.id),
        this.channels.map((channel) => ({ ...channel, memberIds: channel.memberIds.filter((member) => member !== bot.id) })));
      return bot;
    });
    if (removed) await this.hooks?.removed("bot", removed);
    return removed !== false;
  }

  private checkedChannel(value: unknown, current?: CrewChannel): Omit<CrewChannel, "id" | "pinned" | "unread" | "conversationId" | "createdAt" | "extensions"> {
    const draft = (value ?? {}) as Partial<CrewChannel>;
    const name = text(draft.name, 60, "Channel name");
    const leadId = this.bot(checkedId(draft.leadId)).id;
    if (!Array.isArray(draft.memberIds)) throw new Error("Choose the channel's members.");
    const memberIds = [...new Set(draft.memberIds.map((member) => this.bot(checkedId(member)).id))].filter((member) => member !== leadId);
    if (!memberIds.length) throw new Error("Add at least one member besides the lead.");
    if (memberIds.length > MAX_CHANNEL_MEMBERS) throw new Error(`A channel has at most ${MAX_CHANNEL_MEMBERS} members besides its lead.`);
    const responder = draft.responder ?? current?.responder ?? "lead";
    if (!crewResponders.includes(responder)) throw new Error("Choose who answers in the channel.");
    const folder = checkedFolder(draft.folder ?? current?.folder);
    if (current && JSON.stringify(folder) !== JSON.stringify(current.folder)) throw new Error("A channel keeps the folder it was created with. Create another channel to work in another folder.");
    return { name, leadId, memberIds, instructions: text(draft.instructions ?? current?.instructions ?? "", 4000, "Instructions", false), folder, responder };
  }

  saveChannel(id: string | null, value: unknown): Promise<CrewChannel> {
    return this.change(async () => {
      if (id !== null) {
        const current = this.channel(checkedId(id));
        const updated: CrewChannel = { ...current, ...this.checkedChannel(value, current) };
        await this.persist(this.bots, this.channels.map((channel) => channel.id === updated.id ? updated : channel));
        await this.titled(updated.conversationId, updated.name);
        return copy(updated);
      }
      const draft = this.checkedChannel(value);
      const conversation = await this.host.store.newConversation(draft.folder.kind === "project" ? draft.folder.path : undefined, []);
      const channel: CrewChannel = { id: randomUUID(), ...draft, pinned: false, unread: false, conversationId: conversation.id, createdAt: Date.now(), extensions: {} };
      try {
        await this.titled(conversation.id, channel.name);
        await this.persist(this.bots, [...this.channels, channel]);
      } catch (error) {
        await this.host.deleteConversation(conversation.id).catch(() => {});
        throw error;
      }
      return copy(channel);
    });
  }

  async removeChannel(id: string, confirmed = false): Promise<boolean> {
    const removed = await this.change(async () => {
      const channel = this.channel(checkedId(id));
      const files = channel.folder.kind === "project" ? "Your project files are kept." : "This deletes its private folder.";
      if (!confirmed && !await this.host.confirm(`Remove the channel “${channel.name}”?`, `This deletes the channel's group chat. ${files} Its bots and their own conversations are kept.`, "Remove channel")) return false;
      await this.host.deleteConversation(channel.conversationId);
      await this.persist(this.bots, this.channels.filter((entry) => entry.id !== channel.id));
      delete this.speakerLog[channel.conversationId];
      await writeJson(join(this.root, "speakers.json"), this.speakerLog);
      return channel;
    });
    if (removed) await this.hooks?.removed("channel", removed);
    return removed !== false;
  }

  async setFlags(chat: CrewChat, flags: CrewFlags): Promise<void> {
    const { pinned, hidden } = flags ?? {};
    if ((pinned !== undefined && typeof pinned !== "boolean") || (hidden !== undefined && typeof hidden !== "boolean")) throw new Error("Invalid flags.");
    if (hidden !== undefined && chat?.kind !== "bot") throw new Error("Only bots can be hidden.");
    return this.update(chat, (record) => {
      if (pinned !== undefined) record.pinned = pinned;
      if (hidden !== undefined) record.hidden = hidden;
    });
  }
  markRead(chat: CrewChat): Promise<void> {
    return this.update(chat, (record) => { record.unread = false; });
  }
  /** A run of this conversation ended: its bot or channel has a reply the user has not opened. */
  async replied(conversationId: string): Promise<void> {
    const chat = this.chatFor(conversationId);
    if (!chat) return;
    await this.update(chat, (record) => { record.unread = true; });
    this.host.changed?.();
  }

  /** Saves a feature's data on a bot or channel (`extensions[feature]`); undefined removes it. */
  async setExtension(chat: CrewChat, feature: string, value: unknown): Promise<void> {
    if (!CREW_FEATURE_ID.test(feature)) throw new Error("Unknown Crew feature.");
    return this.update(chat, (record) => {
      const next = { ...record.extensions };
      if (value === undefined) delete next[feature]; else next[feature] = structuredClone(value);
      if (!isExtensions(next)) throw new Error("This data is too large to keep on a bot or a channel.");
      record.extensions = next;
    }).then(() => this.host.changed?.());
  }
  /** Rewrites one feature's data on every record, for a feature that changed its format. */
  migrateExtensions(feature: string, migrate: (value: unknown, kind: CrewChatKind) => unknown): Promise<void> {
    return this.change(async () => {
      let changed = false;
      const apply = <T extends CrewBot | CrewChannel>(record: T, kind: CrewChatKind): T => {
        if (!(feature in record.extensions)) return record;
        const value = migrate(record.extensions[feature], kind);
        if (JSON.stringify(value) === JSON.stringify(record.extensions[feature])) return record;
        changed = true;
        const extensions = { ...record.extensions };
        if (value === undefined) delete extensions[feature]; else extensions[feature] = value;
        return { ...record, extensions };
      };
      const bots = this.bots.map((bot) => apply(bot, "bot"));
      const channels = this.channels.map((channel) => apply(channel, "channel"));
      if (changed) await this.persist(bots, channels);
    });
  }

  /**
   * Where a bot or channel works: a project folder of the user's or its private folder. A channel
   * changes folder only here, never through its editor. Files already made stay where they are.
   */
  setFolder(chat: CrewChat, value: unknown): Promise<CrewFolder> {
    return this.change(async () => {
      const folder = checkedFolder(value);
      const record = chat?.kind === "bot" ? this.bot(checkedId(chat.id)) : chat?.kind === "channel" ? this.channel(checkedId(chat.id)) : null;
      if (!record) throw new Error("Choose a bot or a channel.");
      if (!this.host.store.setWorkspace) throw new Error("Changing the folder is not available here.");
      if (this.host.working?.(record.conversationId)) throw new Error(`${record.name} is working. Wait for it to finish, then change its folder.`);
      await this.host.store.setWorkspace(record.conversationId, folder.kind === "project" ? folder.path : null);
      if (chat.kind === "channel") {
        await this.persist(this.bots, this.channels.map((channel) => channel.id === record.id ? { ...channel, folder } : channel));
      }
      this.host.changed?.();
      return folder;
    });
  }


  /** Which bot answered each run of a channel and of its threads (run ids are unique). */
  speakers(channelId: string): Record<string, string> {
    const channel = this.channel(checkedId(channelId));
    const merged: Record<string, string> = {};
    for (const [conversationId, runs] of Object.entries(this.speakerLog)) {
      if (conversationId === channel.conversationId || this.chatFor(conversationId)?.id === channel.id) Object.assign(merged, runs);
    }
    return merged;
  }

  /** The connected accounts whose tools this bot may use, by connector. */
  /**
   * The connected accounts whose tools this bot may use. Each entry is a connector id (every account
   * of it) or `<connector id>/<connection id>` (that one account).
   */
  async setConnectors(botId: string, ids: unknown): Promise<Conversation> {
    const bot = this.bot(checkedId(botId));
    const valid = (id: unknown) => typeof id === "string" && CONNECTOR_ID.test(id.split("/")[0]!) && id.split("/").length <= 2;
    if (!Array.isArray(ids) || !ids.every(valid)) throw new Error("Unknown connector.");
    const accounts = await this.host.connectedAccounts();
    return this.host.store.setConnectors(bot.conversationId, accounts.filter((account) => ids.includes(account.id) || ids.includes(`${account.id}/${account.connectionId}`)));
  }

  /** `id` when it is a fork (or a fork of a fork) of `root`; forks keep the bot's instructions and tools. */
  private forkOf(root: string, id: string): string {
    let current: string | undefined = id;
    for (let depth = 0; current && depth < 32; depth += 1) {
      if (current === root) return id;
      current = this.host.store.get(current).forkedFrom?.id;
    }
    throw new Error("This conversation does not belong to this chat.");
  }
  private plan(chat: CrewChat, prompt: string): CrewRunPlan {
    if (chat?.kind === "bot") {
      const bot = this.bot(checkedId(chat.id));
      return { chat: { kind: "bot", id: bot.id }, conversationId: bot.conversationId, prompt, speaker: bot, teammates: [] };
    }
    if (chat?.kind !== "channel") throw new Error("Choose a bot or a channel.");
    const channel = this.channel(checkedId(chat.id));
    const members = [channel.leadId, ...channel.memberIds].flatMap((id) => this.bots.filter((bot) => bot.id === id));
    const runs = this.speakerLog[channel.conversationId] ?? {};
    const last = this.host.store.get(channel.conversationId).runs.findLast((run) => runs[run]);
    const speaker = channelSpeaker(channel, members, prompt, last && runs[last]);
    return { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, prompt, speaker, channel, teammates: members.filter((bot) => bot !== speaker) };
  }

  /**
   * Starts a run for a bot or channel. `options.attachments` are files already in the conversation's
   * working folder; `options.model` answers this message on another gateway model than the bot's own.
   */
  async send(chat: CrewChat, prompt: string, skill?: SkillRef, options: CrewSendOptions = {}): Promise<Conversation> {
    if (typeof prompt !== "string") throw new Error("Invalid message.");
    const plan: CrewRunPlan = { ...this.plan(chat, prompt), ...(skill ? { skill } : {}), origin: options.origin ?? "person" };
    if (options.conversationId !== undefined) plan.conversationId = this.forkOf(plan.conversationId, checkedId(options.conversationId));
    // A paused or capped bot keeps the message first; then a channel's rounds feature may take it (never a fork's).
    if (await this.hooks?.hold?.(plan)) return this.host.store.get(plan.conversationId);
    // A channel message goes to the feature that runs the channel's rounds, when one is registered.
    if (chat?.kind === "channel" && this.hooks?.dispatch && options.conversationId === undefined) {
      const channel = this.channel(checkedId(chat.id));
      const thread = chat.thread === undefined || chat.thread === channel.conversationId ? undefined : checkedId(chat.thread);
      if (thread !== undefined && this.chatFor(thread)?.id !== channel.id) throw new Error("This thread no longer exists.");
      if (await this.hooks.dispatch(channel, prompt, skill, thread)) return this.host.store.get(thread ?? channel.conversationId);
    }
    const base: RunAdditions = plan.channel
      ? { instructions: channelInstructions(plan.channel, plan.speaker, plan.teammates), agents: channelAgents(plan.channel, plan.teammates, plan.speaker) }
      : { instructions: botInstructions(plan.speaker) };
    return (await this.start(plan, base, skill, options)).conversation;
  }

  /**
   * One turn of one member in a channel, for a feature that runs the channel's rounds: the member
   * answers with `instructions` as its standing instructions and, with `delegate`, may hand work to
   * the other members through the subagent tool.
   */
  async runTurn(request: CrewTurnRequest): Promise<{ conversation: Conversation; runId: string }> {
    const channel = this.channel(checkedId(request?.channelId));
    if (typeof request.prompt !== "string" || typeof request.instructions !== "string") throw new Error("Invalid message.");
    const members = [channel.leadId, ...channel.memberIds].flatMap((id) => this.bots.filter((bot) => bot.id === id));
    const speaker = members.find((bot) => bot.id === request.speakerId);
    if (!speaker) throw new Error("This bot is not a member of the channel.");
    const teammates = members.filter((bot) => bot !== speaker);
    const conversationId = request.conversationId === undefined ? channel.conversationId : checkedId(request.conversationId);
    if (conversationId !== channel.conversationId && this.chatFor(conversationId)?.id !== channel.id) throw new Error("This thread no longer exists.");
    const plan: CrewRunPlan = { chat: { kind: "channel", id: channel.id, ...(conversationId === channel.conversationId ? {} : { thread: conversationId }) }, conversationId, prompt: request.prompt, speaker, channel, teammates };
    return this.start(plan, { instructions: request.instructions, ...(request.delegate ? { agents: channelAgents(channel, teammates, speaker) } : {}) }, request.skill);
  }

  private async start(plan: CrewRunPlan, base: RunAdditions, skill?: SkillRef, options: CrewSendOptions = {}): Promise<{ conversation: Conversation; runId: string }> {
    if (plan.channel) {
      // The speaker's run lends its tools to its teammates, so the channel gets every member's accounts.
      const chosen = new Map<string, ConnectorSelection>();
      for (const bot of [plan.speaker, ...plan.teammates]) for (const account of this.host.store.get(bot.conversationId).connectors ?? []) chosen.set(`${account.id}/${account.connectionId}`, account);
      await this.host.store.setConnectors(plan.conversationId, [...chosen.values()]);
    }
    const extra = await this.hooks?.extend(plan) ?? {};
    const byName = new Map(plan.teammates.map((bot) => [agentName(bot), extra.teammateInstructions?.[bot.id]]));
    const additions: RunAdditions = {
      ...base,
      ...(options.attachments?.length ? { attachments: options.attachments } : {}),
      ...(extra.instructions ? { instructions: `${base.instructions}\n\n${extra.instructions}` } : {}),
      ...(base.agents && extra.teammateInstructions ? { agents: base.agents.map((agent) => {
        const more = byName.get(agent.name);
        return more ? { ...agent, systemPrompt: `${agent.systemPrompt}\n\n${more}` } : agent;
      }) } : {}),
      ...(extra.context ? { context: extra.context } : {}),
      ...(extra.tools?.length ? { tools: extra.tools } : {}),
      ...(extra.toolPolicy ? { toolPolicy: extra.toolPolicy } : {}),
      ...(extra.media ? { media: extra.media } : {}),
    };
    // The message's own model choice wins, then a feature's (voice, images), then the bot's.
    const conversation = await this.host.send(plan.conversationId, plan.prompt, options.model ?? extra.model ?? plan.speaker.model, skill, additions);
    const runId = conversation.runs.at(-1) ?? "";
    if (plan.channel && runId && ID.test(runId)) {
      await this.change(async () => {
        (this.speakerLog[plan.conversationId] ??= {})[runId] = plan.speaker.id;
        await writeJson(join(this.root, "speakers.json"), this.speakerLog);
      });
    }
    return { conversation, runId };
  }
}
