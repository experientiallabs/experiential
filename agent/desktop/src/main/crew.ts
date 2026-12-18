import { randomUUID } from "node:crypto";
import { mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { totalmem } from "node:os";
import { CONNECTOR_ID, CREW_FEATURE_ID, CREW_UNDO_MS, MAX_THREAD_LIMIT, type ConnectorId, type ConnectorSelection, type Conversation, type CrewBot, type CrewBotSettings, type CrewChannel, type CrewChat, type CrewChatKind, type CrewFlags, type CrewFolder, type CrewMove, type CrewRoster, type CrewSendOptions, type CrewSettings, type SkillRef } from "../shared.js";
import { agentName, botInstructions, channelAgents, channelInstructions, channelSpeaker, chiefInstructions, everyBotRules } from "./crew-prompts.js";
import { checkedBot, checkedFolder, checkedSettings, checkedShared, defaultBotSettings, defaultShared, ID, isExtensions, MAX_CHANNEL_MEMBERS, MAX_THREADS, migrateRoster, ROSTER_VERSION, text, type SharedSettings } from "./crew-roster.js";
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
}

/** The parallel thread limit of a bot without its own: min(16, max(3, memory / 2 GB)). */
export function defaultThreadLimit(memory = totalmem()): number {
  return Math.min(MAX_THREAD_LIMIT, Math.max(3, Math.floor(memory / 2 ** 31)));
}

/** Starts the work of a message, or holds it until it can start. Set once by the run scheduler. */
export interface CrewScheduler {
  submit(plan: CrewRunPlan, skill: SkillRef | undefined, options?: CrewSendOptions): Promise<Conversation>;
  /** A bot's work must stop now (it was paused, archived or removed). */
  halt(botId: string): Promise<void>;
  /** A bot or conversation is gone: its waiting messages go too. */
  forget(match: { botId?: string; conversationId?: string }): Promise<void>;
  /** Something that holds messages changed (a bot was resumed or restored, or a limit rose). */
  wake(): void;
}

/** The parts of the app the roster drives. Injected so the roster can be tested without Electron. */
export interface CrewHost {
  store: {
    newConversation(project?: string, connectors?: ConnectorSelection[]): Promise<Conversation>;
    get(id: string): Conversation;
    save(): Promise<void>;
    setConnectors(id: string, connectors: ConnectorSelection[]): Promise<Conversation>;
    setArchived?(id: string, archived: boolean): Promise<void>;
  };
  send(target: string, prompt: string, model: string, skill: SkillRef | undefined, additions: RunAdditions): Promise<Conversation>;
  deleteConversation(id: string): Promise<void>;
  connectedAccounts(): Promise<ConnectorSelection[]>;
  confirm(message: string, detail: string, action: string): Promise<boolean>;
  /** Copies one conversation's chat skills to another (a duplicated bot keeps its skills). */
  copySkills?(from: string, to: string): Promise<void>;
  /** The roster changed outside a renderer request: a reply arrived, or a feature saved its data. */
  changed?(): void;
}

/** Who in a channel the user stopped; set once by the holds module. */
export interface CrewHolding {
  /** Applies hold and release words in a channel message, before it is planned. */
  directive(channel: CrewChannel, members: readonly CrewBot[], prompt: string): void;
  held(channelId: string): ReadonlySet<string>;
  /** Messages a released member missed, for its next turn's instructions (and forgets them). */
  replay(channelId: string, botId: string): string | null;
}
/** The bots' SOUL.md files and change history; set once by the soul module. */
export interface CrewSoulHooks {
  written(bot: CrewBot): Promise<void>;
  record(botId: string, change: { field: "instructions" | "profile" | "model" | "settings"; summary: string; before?: string }): Promise<void>;
  removed(botId: string): Promise<void>;
}

/** What Crew features add around the roster; set once by the feature host. */
export interface CrewHooks {
  /** Instructions and tools features add to one run. */
  extend(plan: CrewRunPlan): Promise<RunAdditions>;
  removed(kind: CrewChatKind, record: CrewBot | CrewChannel): Promise<void>;
}

const copy = <T extends CrewBot | CrewChannel>(record: T): T => structuredClone(record);

/** The bots and channels of the Crew variant, saved in one owner-only file beside the conversations. */
export class CrewRosterStore {
  private bots: CrewBot[] = [];
  private channels: CrewChannel[] = [];
  /** Which bot answered each channel run: conversation id, then run id. */
  private speakerLog: Record<string, Record<string, string>> = {};
  private shared: SharedSettings = defaultShared();
  /** Bots removed in the last few seconds, which `restoreBot` can still bring back. */
  private removing = new Map<string, { bot: CrewBot; index: number; channels: Record<string, number>; timer: ReturnType<typeof setTimeout> }>();
  private writing: Promise<unknown> = Promise.resolve();
  hooks: CrewHooks | null = null;
  scheduler: CrewScheduler | null = null;
  holding: CrewHolding | null = null;
  soul: CrewSoulHooks | null = null;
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
    this.shared = roster.shared;
    if ((saved as { version?: unknown }).version !== ROSTER_VERSION) await this.persist(this.bots, this.channels);
    // Removals the app closed before finishing.
    try {
      const pending = JSON.parse(await readFile(join(this.root, "removed.json"), "utf8")) as unknown;
      if (Array.isArray(pending)) for (const id of pending) if (typeof id === "string" && ID.test(id)) await this.host.deleteConversation(id).catch(() => {});
    } catch { /* Nothing was being removed. */ }
    await writeJson(join(this.root, "removed.json"), []);
    try {
      const log = JSON.parse(await readFile(join(this.root, "speakers.json"), "utf8")) as unknown;
      if (log && typeof log === "object" && !Array.isArray(log)) this.speakerLog = log as typeof this.speakerLog;
    } catch { /* A missing or damaged log only loses who answered older channel messages. */ }
  }

  roster(): CrewRoster {
    return { bots: this.bots.map(copy), channels: this.channels.map(copy) };
  }
  /** The bot or channel whose conversation this is; a bot's other threads name the thread. */
  chatFor(conversationId: string): CrewChat | null {
    const bot = this.bots.find((entry) => entry.conversationId === conversationId);
    if (bot) return { kind: "bot", id: bot.id };
    const owner = this.bots.find((entry) => entry.threads.includes(conversationId));
    if (owner) return { kind: "bot", id: owner.id, thread: conversationId };
    const channel = this.channels.find((entry) => entry.conversationId === conversationId);
    return channel ? { kind: "channel", id: channel.id } : null;
  }

  /** One change at a time, each saved before the next starts. */
  private change<T>(action: () => Promise<T>): Promise<T> {
    const result = this.writing.then(action);
    this.writing = result.catch(() => {});
    return result;
  }
  private async persist(bots: CrewBot[], channels: CrewChannel[], shared = this.shared): Promise<void> {
    // A chief that left the roster is no chief.
    if (shared.chiefId && !bots.some((bot) => bot.id === shared.chiefId)) shared = { ...shared, chiefId: null };
    await writeJson(join(this.root, "roster.json"), { version: ROSTER_VERSION, ...shared, bots, channels });
    this.bots = bots;
    this.channels = channels;
    this.shared = shared;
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
  private async createBot(draft: ReturnType<typeof checkedBot>, extensions: CrewBot["extensions"], from?: CrewBot, settings: CrewBotSettings = defaultBotSettings()): Promise<CrewBot> {
    const clash = this.bots.find((bot) => agentName(bot) === agentName(draft));
    if (clash) throw new Error(`${clash.name} already uses this name. Choose another name.`);
    const connectors = from ? this.host.store.get(from.conversationId).connectors ?? [] : [];
    const conversation = await this.host.store.newConversation(undefined, connectors);
    const bot: CrewBot = { id: randomUUID(), ...draft, pinned: false, hidden: false, unread: false, paused: false, archivedAt: null,
      conversationId: conversation.id, threads: [], folders: [], threadMeta: {}, settings, createdAt: Date.now(), extensions };
    try {
      await this.titled(conversation.id, bot.name);
      if (from) await this.host.copySkills?.(from.conversationId, conversation.id);
      await this.persist([...this.bots, bot], this.channels);
    } catch (error) {
      await this.host.deleteConversation(conversation.id).catch(() => {});
      throw error;
    }
    if (bot.personality) await this.soul?.written(bot).catch(() => {});
    return copy(bot);
  }

  saveBot(id: string | null, value: unknown): Promise<CrewBot> {
    return this.change(async () => {
      const draft = checkedBot(value);
      const settings = (value as { settings?: unknown }).settings;
      if (id === null) return this.createBot(draft, {}, undefined, checkedSettings(settings));
      const current = this.bot(checkedId(id));
      const clash = this.bots.find((bot) => bot.id !== current.id && agentName(bot) === agentName(draft));
      if (clash) throw new Error(`${clash.name} already uses this name. Choose another name.`);
      // A draft without a picture keeps the bot's own.
      const updated: CrewBot = { ...current, ...draft, avatar: (value as { avatar?: unknown }).avatar === undefined ? current.avatar : draft.avatar,
        settings: checkedSettings(settings, current.settings) };
      if (updated.settings.threadLimit !== current.settings.threadLimit) queueMicrotask(() => this.scheduler?.wake());
      await this.persist(this.bots.map((bot) => bot.id === updated.id ? updated : bot), this.channels);
      await this.titled(updated.conversationId, updated.name);
      await this.recordChanges(current, updated).catch(() => {});
      return copy(updated);
    });
  }

  /** Tells the soul module what changed: the file mirrors the instructions, and the history lists each change. */
  private async recordChanges(before: CrewBot, after: CrewBot): Promise<void> {
    if (!this.soul) return;
    if (before.personality !== after.personality) {
      await this.soul.written(after);
      await this.soul.record(after.id, { field: "instructions", summary: "Changed its standing instructions", before: before.personality });
    }
    const profile = (["name", "role", "color"] as const).filter((key) => before[key] !== after[key]);
    if (profile.length || JSON.stringify(before.avatar) !== JSON.stringify(after.avatar)) {
      await this.soul.record(after.id, { field: "profile", summary: before.name !== after.name ? `Renamed from ${before.name} to ${after.name}` : "Changed its profile" });
    }
    if (before.model !== after.model) await this.soul.record(after.id, { field: "model", summary: `Model set to ${after.model}` });
    if (JSON.stringify(before.settings) !== JSON.stringify(after.settings)) await this.soul.record(after.id, { field: "settings", summary: "Changed its settings" });
  }

  /** Saves one change to a bot, keeping every field the patch leaves out. */
  patchBot(id: string, patch: unknown): Promise<CrewBot> {
    if (!patch || typeof patch !== "object" || Array.isArray(patch)) return Promise.reject(new Error("Invalid change."));
    const current = this.bot(checkedId(id));
    const { name, role, personality, model, color, avatar } = current;
    const { settings, ...profile } = patch as Record<string, unknown>;
    return this.saveBot(current.id, { name, role, personality, model, color, avatar, ...profile, settings: settings ?? {} });
  }

  /** A new bot with the same profile, skills, connectors and feature data, named "<name> 2" (or the next free number). */
  duplicateBot(id: string): Promise<CrewBot> {
    return this.change(async () => {
      const source = this.bot(checkedId(id));
      const base = source.name.replace(/ \d+$/, "").slice(0, 36);
      let number = 2;
      while (this.bots.some((bot) => agentName(bot) === agentName({ name: `${base} ${number}` }))) number += 1;
      const { name: _name, role, personality, model, color, avatar } = source;
      return this.createBot({ name: `${base} ${number}`, role, personality, model, color, avatar }, structuredClone(source.extensions), source, structuredClone(source.settings));
    });
  }

  /**
   * Takes a bot out of the roster now and deletes it, its conversations and their files after
   * `CREW_UNDO_MS`, unless `restoreBot` brings it back first. Its work stops at once.
   */
  async removeBot(id: string): Promise<boolean> {
    const removed = await this.change(async () => {
      const bot = this.bot(checkedId(id));
      const leads = this.channels.filter((channel) => channel.leadId === bot.id);
      if (leads.length) throw new Error(`${bot.name} leads ${leads.map((channel) => `“${channel.name}”`).join(", ")}. Choose another lead or remove the channel first.`);
      const index = this.bots.indexOf(bot);
      const channels = Object.fromEntries(this.channels.flatMap((channel) => channel.memberIds.includes(bot.id) ? [[channel.id, channel.memberIds.indexOf(bot.id)]] : []));
      await this.persist(this.bots.filter((entry) => entry.id !== bot.id),
        this.channels.map((channel) => ({ ...channel, memberIds: channel.memberIds.filter((member) => member !== bot.id) })));
      const timer = setTimeout(() => void this.purge(bot.id).catch(() => {}), CREW_UNDO_MS);
      this.removing.set(bot.id, { bot, index, channels, timer });
      await this.savePending();
      return bot;
    });
    await this.scheduler?.halt(removed.id);
    return true;
  }
  private savePending(): Promise<void> {
    return writeJson(join(this.root, "removed.json"), [...this.removing.values()].flatMap(({ bot }) => [bot.conversationId, ...bot.threads]));
  }
  /** Finishes a removal: the bot's conversations, waiting messages and feature data go. */
  private async purge(id: string): Promise<void> {
    const entry = this.removing.get(id);
    if (!entry) return;
    this.removing.delete(id);
    await this.scheduler?.forget({ botId: id });
    for (const conversation of [entry.bot.conversationId, ...entry.bot.threads]) await this.host.deleteConversation(conversation).catch(() => {});
    await this.change(() => this.savePending());
    await this.soul?.removed(id).catch(() => {});
    await this.hooks?.removed("bot", entry.bot);
  }
  /** Brings back a bot removed in the last few seconds, in its place and its channels. */
  restoreBot(id: string): Promise<boolean> {
    return this.change(async () => {
      const entry = this.removing.get(checkedId(id));
      if (!entry) return false;
      clearTimeout(entry.timer);
      this.removing.delete(entry.bot.id);
      const bots = [...this.bots];
      bots.splice(Math.min(entry.index, bots.length), 0, entry.bot);
      const channels = this.channels.map((channel) => {
        const at = entry.channels[channel.id];
        if (at === undefined || channel.memberIds.includes(entry.bot.id) || channel.memberIds.length >= MAX_CHANNEL_MEMBERS) return channel;
        const memberIds = [...channel.memberIds];
        memberIds.splice(at, 0, entry.bot.id);
        return { ...channel, memberIds };
      });
      await this.persist(bots, channels);
      await this.savePending();
      this.host.changed?.();
      return true;
    });
  }
  /** Finishes every pending removal now (the app is closing). */
  async flushRemovals(): Promise<void> {
    for (const [id, entry] of [...this.removing]) { clearTimeout(entry.timer); await this.purge(id); }
  }

  /** An archived bot leaves the sidebar and starts no work; restoring it brings it back as it was (paused or not). */
  async archiveBot(id: string, archived: unknown): Promise<void> {
    if (typeof archived !== "boolean") throw new Error("Invalid change.");
    const bot = this.bot(checkedId(id));
    if (archived) {
      const leads = this.channels.filter((channel) => channel.leadId === bot.id);
      if (leads.length) throw new Error(`${bot.name} leads ${leads.map((channel) => `“${channel.name}”`).join(", ")}. Choose another lead before archiving it.`);
    }
    await this.update({ kind: "bot", id: bot.id }, (record) => { record.archivedAt = archived ? Date.now() : null; });
    if (archived) await this.scheduler?.halt(bot.id); else this.scheduler?.wake();
    this.host.changed?.();
  }

  /** Pauses or resumes every bot that is not archived. */
  async pauseAll(paused: unknown): Promise<void> {
    if (typeof paused !== "boolean") throw new Error("Invalid change.");
    await this.change(() => this.persist(this.bots.map((bot) => bot.archivedAt === null ? { ...bot, paused } : bot), this.channels));
    if (paused) for (const bot of this.bots) await this.scheduler?.halt(bot.id);
    else this.scheduler?.wake();
    this.host.changed?.();
  }

  /** Moves a bot or channel before or after another of the same kind; the file keeps sidebar order. */
  move(value: unknown): Promise<void> {
    return this.change(async () => {
      const move = (value ?? {}) as Partial<CrewMove>;
      if (move.edge !== "before" && move.edge !== "after") throw new Error("Invalid move.");
      const id = checkedId(move.id), target = checkedId(move.target);
      const reorder = <T extends { id: string }>(records: T[]): T[] => {
        const moving = records.find((record) => record.id === id);
        if (!moving || !records.some((record) => record.id === target)) throw new Error("This bot or channel no longer exists.");
        if (id === target) return records;
        const rest = records.filter((record) => record.id !== id);
        const at = rest.findIndex((record) => record.id === target) + (move.edge === "after" ? 1 : 0);
        return [...rest.slice(0, at), moving, ...rest.slice(at)];
      };
      if (move.kind === "bot") await this.persist(reorder(this.bots), this.channels);
      else if (move.kind === "channel") await this.persist(this.bots, reorder(this.channels));
      else throw new Error("Invalid move.");
    });
  }

  /** A bot's thread by its conversation id, checked to belong to the bot. */
  private thread(chat: CrewChat): { bot: CrewBot; conversationId: string } {
    if (chat?.kind !== "bot") throw new Error("Only bots have threads.");
    const bot = this.bot(checkedId(chat.id));
    if (chat.thread === undefined || chat.thread === bot.conversationId) return { bot, conversationId: bot.conversationId };
    const id = checkedId(chat.thread);
    if (!bot.threads.includes(id)) throw new Error("This thread no longer exists.");
    return { bot, conversationId: id };
  }
  /** Starts another conversation with a bot, in its working folder unless `folder` says otherwise. */
  newThread(botId: string, folder?: unknown): Promise<CrewChat> {
    return this.change(async () => {
      const bot = this.bot(checkedId(botId));
      if (bot.threads.length >= MAX_THREADS) throw new Error(`${bot.name} has ${MAX_THREADS} threads. Delete some before starting another.`);
      const place: CrewFolder = folder === undefined ? bot.settings.folder : checkedFolder(folder);
      const connectors = this.host.store.get(bot.conversationId).connectors ?? [];
      const conversation = await this.host.store.newConversation(place.kind === "project" ? place.path : undefined, connectors);
      try {
        await this.host.copySkills?.(bot.conversationId, conversation.id);
        await this.persist(this.bots.map((entry) => entry.id === bot.id ? { ...entry, threads: [...entry.threads, conversation.id] } : entry), this.channels);
      } catch (error) {
        await this.host.deleteConversation(conversation.id).catch(() => {});
        throw error;
      }
      return { kind: "bot" as const, id: bot.id, thread: conversation.id };
    });
  }
  async renameThread(chat: CrewChat, title: unknown): Promise<void> {
    const { conversationId } = this.thread(chat);
    await this.titled(conversationId, text(title, 80, "Title"));
    this.host.changed?.();
  }
  /** Makes a thread the bot's main conversation; the old main one becomes a thread. */
  setMainThread(chat: CrewChat): Promise<void> {
    return this.change(async () => {
      const { bot, conversationId } = this.thread(chat);
      if (conversationId === bot.conversationId) return;
      await this.persist(this.bots.map((entry) => entry.id === bot.id
        ? { ...entry, conversationId, threads: [...entry.threads.filter((id) => id !== conversationId), bot.conversationId] } : entry), this.channels);
    });
  }
  async archiveThread(chat: CrewChat, archived: unknown): Promise<void> {
    if (typeof archived !== "boolean") throw new Error("Invalid change.");
    const { bot, conversationId } = this.thread(chat);
    if (conversationId === bot.conversationId) throw new Error(`Choose another main thread for ${bot.name} first.`);
    await this.host.store.setArchived?.(conversationId, archived);
    this.host.changed?.();
  }
  async deleteThread(chat: CrewChat, confirmed = false): Promise<boolean> {
    const { bot, conversationId } = this.thread(chat);
    if (conversationId === bot.conversationId) throw new Error(`Choose another main thread for ${bot.name} first.`);
    const title = this.host.store.get(conversationId).title;
    if (!confirmed && !await this.host.confirm(`Delete “${title}”?`, `This permanently deletes this conversation with ${bot.name} and the files in its folder.`, "Delete thread")) return false;
    await this.scheduler?.forget({ conversationId });
    await this.host.deleteConversation(conversationId);
    await this.change(() => this.persist(this.bots.map((entry) => entry.id === bot.id ? { ...entry, threads: entry.threads.filter((id) => id !== conversationId),
      threadMeta: Object.fromEntries(Object.entries(entry.threadMeta).filter(([id]) => id !== conversationId)) } : entry), this.channels));
    return true;
  }

  settings(): CrewSettings { return { ...structuredClone(this.shared), defaultThreadLimit: defaultThreadLimit() }; }
  /** Saves rules for every bot, turn limits and cache warming; `turnLimits` and `chiefId` have their own calls. */
  saveSettings(value: unknown): Promise<CrewSettings> {
    return this.change(async () => {
      const { rules, groupTurnMinutes, stallMinutes, keepWarm } = (value ?? {}) as Partial<CrewSettings>;
      await this.persist(this.bots, this.channels, checkedShared({ rules, groupTurnMinutes, stallMinutes, keepWarm }, this.bots, this.shared));
      return this.settings();
    });
  }
  setTurnLimit(conversationId: unknown, minutes: unknown): Promise<void> {
    return this.change(async () => {
      const id = checkedId(conversationId);
      const turnLimits = { ...this.shared.turnLimits };
      if (minutes === null) delete turnLimits[id]; else turnLimits[id] = minutes as number;
      await this.persist(this.bots, this.channels, checkedShared({ turnLimits }, this.bots, this.shared));
    });
  }
  /** Makes a bot the Chief of Staff (null: none). The chief can hand work to every other bot from its own chat. */
  setChief(botId: unknown): Promise<void> {
    return this.change(async () => {
      const chiefId = botId === null ? null : this.bot(checkedId(botId)).id;
      await this.persist(this.bots, this.channels, checkedShared({ chiefId }, this.bots, this.shared));
    }).then(() => this.host.changed?.());
  }
  /** Applies a change to one bot, saved; for modules that own a part of the bot (thread folders). */
  async updateBot(id: string, change: (bot: CrewBot) => void): Promise<CrewBot> {
    await this.update({ kind: "bot", id: checkedId(id) }, (record) => change(record));
    this.host.changed?.();
    return copy(this.bot(id));
  }
  /** The most threads this bot runs at once. */
  threadLimit(bot: CrewBot): number { return bot.settings.threadLimit ?? defaultThreadLimit(); }
  /** Every conversation the bot answers in directly: its main conversation and threads. */
  conversationsOf(bot: CrewBot): string[] { return [bot.conversationId, ...bot.threads]; }
  /** Whether tools in this conversation run without asking: its bot (or every member of its channel) allows it. */
  trusts(conversationId: string): boolean {
    const chat = this.chatFor(conversationId);
    if (!chat) return false;
    if (chat.kind === "bot") return this.bot(chat.id).settings.approval === "allow";
    const channel = this.channel(chat.id);
    return [channel.leadId, ...channel.memberIds].every((id) => this.bots.find((bot) => bot.id === id)?.settings.approval !== "ask");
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
    if (!["lead", "mentioned", "auto"].includes(responder)) throw new Error("Choose who answers in the channel.");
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

  async removeChannel(id: string): Promise<boolean> {
    const removed = await this.change(async () => {
      const channel = this.channel(checkedId(id));
      const files = channel.folder.kind === "project" ? "Your project files are kept." : "This deletes its private folder.";
      if (!await this.host.confirm(`Remove the channel “${channel.name}”?`, `This deletes the channel's group chat. ${files} Its bots and their own conversations are kept.`, "Remove channel")) return false;
      await this.scheduler?.forget({ conversationId: channel.conversationId });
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
    const { pinned, hidden, unread, paused } = flags ?? {};
    if (![pinned, hidden, unread, paused].every((value) => value === undefined || typeof value === "boolean")) throw new Error("Invalid flags.");
    if ((hidden !== undefined || paused !== undefined) && chat?.kind !== "bot") throw new Error("Only bots can be hidden or paused.");
    await this.update(chat, (record) => {
      if (pinned !== undefined) record.pinned = pinned;
      if (hidden !== undefined) record.hidden = hidden;
      if (unread !== undefined) record.unread = unread;
      if (paused !== undefined) record.paused = paused;
    });
    if (paused === true) await this.scheduler?.halt(chat.id);
    if (paused === false) this.scheduler?.wake();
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

  /** The bot that answered a run: a channel's speaker, or the bot whose conversation it is. */
  speakerOf(conversationId: string, runId: string): string | null {
    const chat = this.chatFor(conversationId);
    if (chat?.kind === "bot") return chat.id;
    return this.speakerLog[conversationId]?.[runId] ?? null;
  }
  speakers(channelId: string): Record<string, string> {

    return { ...this.speakerLog[this.channel(checkedId(channelId)).conversationId] };
  }

  /** The connected accounts whose tools this bot may use, by connector. */
  async setConnectors(botId: string, ids: unknown): Promise<Conversation> {
    const bot = this.bot(checkedId(botId));
    if (!Array.isArray(ids) || !ids.every((id) => typeof id === "string" && CONNECTOR_ID.test(id))) throw new Error("Unknown connector.");
    const accounts = await this.host.connectedAccounts();
    return this.host.store.setConnectors(bot.conversationId, accounts.filter((account) => ids.includes(account.id)));
  }

  /** Who answers a message now, and where. Throws when no one can (a missing bot, channel or thread). */
  plan(chat: CrewChat, prompt: string): CrewRunPlan {
    if (chat?.kind === "bot") {
      const { bot, conversationId } = this.thread(chat);
      // The chief of staff can hand work to every other bot that is not paused or archived.
      const teammates = this.shared.chiefId === bot.id ? this.bots.filter((other) => other.id !== bot.id && other.archivedAt === null && !other.paused) : [];
      return { chat: { kind: "bot", id: bot.id, ...(conversationId === bot.conversationId ? {} : { thread: conversationId }) }, conversationId, prompt, speaker: bot, teammates };
    }
    if (chat?.kind !== "channel") throw new Error("Choose a bot or a channel.");
    const channel = this.channel(checkedId(chat.id));
    // Archived and paused members sit the message out; the lead always answers.
    const everyone = [channel.leadId, ...channel.memberIds].flatMap((id) => this.bots.filter((bot) => bot.id === id));
    this.holding?.directive(channel, everyone, prompt);
    const held = this.holding?.held(channel.id) ?? new Set<string>();
    // Archived, paused and stopped members sit the message out; the lead answers unless the user stopped it.
    const members = everyone.filter((bot) => !held.has(bot.id) && (bot.id === channel.leadId || (bot.archivedAt === null && !bot.paused)));
    if (!members.length) throw new Error(`Everyone in “${channel.name}” is stopped. @mention a bot or say resume to bring it back.`);
    const runs = this.speakerLog[channel.conversationId] ?? {};
    const last = this.host.store.get(channel.conversationId).runs.findLast((run) => runs[run]);
    const speaker = channelSpeaker({ ...channel, leadId: members.some((bot) => bot.id === channel.leadId) ? channel.leadId : members[0]!.id }, members, prompt, last && runs[last]);
    return { chat: { kind: "channel", id: channel.id }, conversationId: channel.conversationId, prompt, speaker, channel, teammates: members.filter((bot) => bot !== speaker) };
  }

  /** Sends a message: it starts now, or waits in the scheduler's queue for its bot. */
  async send(chat: CrewChat, prompt: string, skill?: SkillRef, options?: CrewSendOptions): Promise<Conversation> {
    if (typeof prompt !== "string") throw new Error("Invalid message.");
    const plan = this.plan(chat, prompt);
    if (plan.speaker.archivedAt !== null) throw new Error(`${plan.speaker.name} is archived. Restore it to send a message.`);
    return this.scheduler ? this.scheduler.submit(plan, skill, options) : this.start(plan, skill);
  }

  /** The roster's own part of a run: who the speaker is, its channel or team, and the rules for every bot. */
  baseAdditions(plan: CrewRunPlan): RunAdditions {
    const base: RunAdditions = plan.channel
      ? { instructions: channelInstructions(plan.channel, plan.speaker, plan.teammates), agents: channelAgents(plan.channel, plan.teammates) }
      : plan.teammates.length
        ? { instructions: chiefInstructions(plan.speaker, plan.teammates), agents: channelAgents(null, plan.teammates) }
        : { instructions: botInstructions(plan.speaker) };
    const replay = plan.channel ? this.holding?.replay(plan.channel.id, plan.speaker.id) : null;
    base.instructions = [base.instructions, everyBotRules(this.shared.rules, plan.speaker), replay].filter(Boolean).join("\n\n");
    return base;
  }

  /** Starts a planned message now. The scheduler calls it when the message's turn comes. */
  /**
   * Refreshes the prompt cache of an idle conversation: the same instructions, tools and model as its
   * next turn would have, as a hidden one-token run.
   */
  async warm(conversationId: string): Promise<void> {
    // Bots' conversations only: planning a channel message reads it for hold words and replays.
    const chat = this.chatFor(conversationId);
    if (chat?.kind !== "bot") return;
    const plan = this.plan(chat, "Refresh the prompt cache.");
    if (plan.speaker.archivedAt !== null || plan.speaker.paused) return;
    await this.start(plan, undefined, true);
  }
  /** Whether a conversation's bot keeps its prompt cache warm: its own choice, else the app's. */
  keepsWarm(conversationId: string): boolean {
    const chat = this.chatFor(conversationId);
    const bot = chat?.kind === "bot" ? this.bots.find((entry) => entry.id === chat.id) : undefined;
    if (!bot) return false;
    return bot.settings.keepWarm === "default" ? this.shared.keepWarm : bot.settings.keepWarm === "on";
  }

  async start(plan: CrewRunPlan, skill?: SkillRef, warm = false): Promise<Conversation> {
    const prompt = plan.prompt;
    const base = this.baseAdditions(plan);
    if (plan.channel) {
      // The speaker's run lends its tools to its teammates, so the channel gets every member's accounts.
      const chosen = new Map<ConnectorId, ConnectorSelection>();
      for (const bot of [plan.speaker, ...plan.teammates]) for (const account of this.host.store.get(bot.conversationId).connectors ?? []) chosen.set(account.id, account);
      await this.host.store.setConnectors(plan.conversationId, [...chosen.values()]);
    }
    const extra = await this.hooks?.extend(plan) ?? {};
    const additions: RunAdditions = {
      ...base,
      ...(extra.instructions ? { instructions: `${base.instructions}\n\n${extra.instructions}` } : {}),
      ...(extra.tools?.length ? { tools: extra.tools } : {}),
      reasoningEffort: plan.speaker.settings.reasoningEffort,
      fallbackModels: plan.speaker.settings.fallbackModels.filter((model) => model !== plan.speaker.model),
      ...(warm ? { warm: true } : {}),
    };
    const conversation = await this.host.send(plan.conversationId, prompt, plan.speaker.model, skill, additions);
    const runId = conversation.runs.at(-1);
    if (!warm && plan.channel && runId && ID.test(runId)) {
      await this.change(async () => {
        (this.speakerLog[plan.conversationId] ??= {})[runId] = plan.speaker.id;
        await writeJson(join(this.root, "speakers.json"), this.speakerLog);
      });
    }
    return conversation;
  }
}
