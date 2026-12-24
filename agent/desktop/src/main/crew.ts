import { randomUUID } from "node:crypto";
import { avatarsFromFiles, avatarsToFiles } from "./crew/avatar-files.js";
import { mkdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { totalmem } from "node:os";
import { CONNECTOR_ID, CREW_FEATURE_ID, CREW_MEMBERS_CHANGED, CREW_UNDO_MS, crewEfforts, crewResponders, MAX_THREAD_LIMIT, type ConnectorId, type ConnectorSelection, type Conversation, type CrewBot, type CrewBotSettings, type CrewChangeOrigin, type CrewChannel, type CrewChat, type CrewChatKind, type CrewFlags, type CrewFolder, type CrewMove, type CrewRoster, type CrewSendOptions as CrewSendMode, type CrewSettings, type CrewStagedFile, type SkillRef } from "../shared.js";
import { agentName, botInstructions, channelAgents, channelInstructions, channelSpeaker, chiefInstructions, everyBotRules } from "./crew-prompts.js";
import { archiveRefusal } from "../crew-archive.js";
import { checkedBot, checkedFolder, checkedSettings, checkedShared, newBotSettings, defaultBotSettings, defaultShared, ID, isExtensions, MAX_CHANNEL_MEMBERS, MAX_THREADS, migrateRoster, ROSTER_VERSION, text, type SharedSettings } from "./crew-roster.js";
import type { RunAdditions } from "./service.js";
import { checkedId, writeJson } from "./storage.js";
import { appBackupModel } from "./crew-features/app-models.js";
import { CLOUD_FEATURE_ID } from "../cloud-types.js";

/** A bot that is a cloud agent (`extensions.cloud`, features/cloud): it never runs on this computer. */
const isCloudBot = (bot: CrewBot): boolean => !!bot.extensions?.[CLOUD_FEATURE_ID];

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
  /**
   * For the crew's Chief of Staff when departments exist: each teammate's department by bot id, and
   * which teammates are that department's chief. Absent otherwise.
   */
  chiefTeam?: ChiefTeamRoles;
  /** The skill the message runs, when the person chose one. */
  skill?: SkillRef;
  /** Who started the run: a person in the app, a feature (a trigger or schedule), or a teammate's hand-off (GP-20). */
  origin?: "person" | "feature" | "hand-off";
}

/** Per-message choices of a Crew send: P2's send mode and retry id, and the message's own files, model and fork. */
export interface CrewSendOptions extends CrewSendMode {
  /** Paths relative to the conversation's working folder. */
  attachments?: string[];
  /** A gateway model id that answers instead of the bot's own. */
  model?: string;
  /** A reasoning effort for this message instead of the bot's own. */
  effort?: string;
  /** A fork of the chat's conversation to send in, instead of the conversation itself. */
  conversationId?: string;
  /** Who started the run: a person in the app (the default), a feature (a trigger or schedule), or a teammate's hand-off. */
  origin?: "person" | "feature" | "hand-off";
  /** Files still in the chat's staging folder: copied into the conversation's folder when the message starts. */
  staged?: CrewStagedFile[];
  /** Hears what the scheduler did with the message (main only; not sent over IPC). */
  outcome?(result: CrewSendOutcome): void;
}
/** What happened to a sent message: it started, went into the running turn, or waits in the queue (`id`). */
export type CrewSendOutcome = { delivered: "started" } | { delivered: "steered" } | { delivered: "queued"; id: string };

/** What a waiting message keeps for when it starts: its files, its model, and whether it goes to a fork. */
export interface CrewStartExtras {
  attachments?: string[];
  /** Staged files the scheduler delivers into the conversation's folder when the message starts. */
  staged?: CrewStagedFile[];
  model?: string;
  effort?: string;
  /** The plan's conversation is a fork of the chat's; the scheduler keeps it when it plans again. */
  fork?: boolean;
}
/** How one run starts: a message's extras, a feature's own standing instructions for a turn, or a cache refresh. */
export interface CrewStartOptions extends CrewStartExtras {
  base?: RunAdditions;
  warm?: boolean;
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

/** The parallel thread limit of a bot without its own: min(16, max(3, memory / 2 GB)). */
export function defaultThreadLimit(memory = totalmem()): number {
  return Math.min(MAX_THREAD_LIMIT, Math.max(3, Math.floor(memory / 2 ** 31)));
}

/** Starts the work of a message, or holds it until it can start. Set once by the run scheduler. */
export interface CrewScheduler {
  submit(plan: CrewRunPlan, skill: SkillRef | undefined, options?: CrewSendOptions, extras?: CrewStartExtras): Promise<Conversation>;
  /** A bot's work must stop now (it was paused, archived or removed). */
  halt(botId: string): Promise<void>;
  /** A bot or conversation is gone: its waiting messages go too. */
  forget(match: { botId?: string; conversationId?: string }): Promise<void>;
  /** Something that holds messages changed (a bot was resumed or restored, or a limit rose). */
  wake(): void;
  /** A channel turn a feature started outside the queue: it holds its member's thread slot until it ends. */
  turnStarted?(conversationId: string, botId: string): () => void;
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
    setArchived?(id: string, archived: boolean): Promise<void>;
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
  record(botId: string, change: { field: "instructions" | "profile" | "model" | "settings"; summary: string; before?: string; by?: string; via?: CrewChangeOrigin["via"] }): Promise<void>;
  removed(botId: string): Promise<void>;
}

/** What Crew features add around the roster; set once by the feature host. */
/** How the crew's Chief of Staff reaches the crew when it is organized in departments. */
export interface ChiefTeamRoles { departments: Record<string, { name: string; chief: boolean }> }
/** A feature's answer for who the Chief of Staff hands work to: the teammates, and their departments. */
export interface ChiefTeam extends ChiefTeamRoles { teammates: CrewBot[] }

export interface CrewHooks {
  /** Instructions, recalled context, teammate instructions (by bot id) and tools features add to one run. */
  extend(plan: CrewRunPlan): Promise<RunAdditions & { teammateInstructions?: Record<string, string>; teammateExcludedTools?: Record<string, string[]> }>;
  removed(kind: CrewChatKind, record: CrewBot | CrewChannel): Promise<void>;
  /** True when a feature keeps this message instead of running it now. */
  hold?(plan: CrewRunPlan): Promise<boolean>;
  /** True when a feature's spend cap keeps this message waiting in the run scheduler's queue (reason `cap`). */
  capped?(plan: CrewRunPlan): boolean;
  /** Takes a channel message instead of the default single run (a feature that runs rounds); false leaves it to the roster. */
  dispatch?(channel: CrewChannel, prompt: string, skill?: SkillRef, thread?: string, mode?: "queue" | "steer"): Promise<boolean | "steered">;
  /** The bot or channel a conversation the roster does not list belongs to (a channel's thread). */
  owner?(conversationId: string): CrewChat | null;
  /** Who the crew's Chief of Staff hands work to (department chiefs, when departments exist); null keeps every bot. */
  chiefTeam?(chief: CrewBot, bots: readonly CrewBot[]): ChiefTeam | null;
}

const copy = <T extends CrewBot | CrewChannel>(record: T): T => structuredClone(record);
/** Who was in a channel when an editor opened (lead and members) still is. */
function sameMembers(expected: unknown, channel: CrewChannel): boolean {
  const value = expected as { leadId?: unknown; memberIds?: unknown } | null;
  if (!value || typeof value.leadId !== "string" || !Array.isArray(value.memberIds)) throw new Error("Invalid expected members.");
  const set = (ids: readonly unknown[]) => [...new Set(ids)].sort().join("\n");
  return value.leadId === channel.leadId && set(value.memberIds) === set(channel.memberIds);
}

/** The bots and channels of the Crew variant, saved in one owner-only file beside the conversations. */
export class CrewRosterStore {
  private bots: CrewBot[] = [];
  private channels: CrewChannel[] = [];
  /** Which bot answered each channel run: conversation id, then run id. */
  private speakerLog: Record<string, Record<string, string>> = {};
  /** The bot answering each channel conversation's latest run, whose approval level covers it. */
  private answering = new Map<string, string>();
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
    let inlinePictures = false;
    try {
      const text = await readFile(join(this.root, "roster.json"), "utf8");
      inlinePictures = text.includes("\"data:image/");
      saved = await avatarsFromFiles(this.root, JSON.parse(text));
    }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
      throw error instanceof SyntaxError ? new Error("The Crew roster file is damaged. Move it aside to start a new roster.") : error;
    }
    const roster = migrateRoster(saved);
    this.bots = roster.bots;
    this.channels = roster.channels;
    this.shared = roster.shared;
    // An older roster kept pictures inline: written again, they move to files.
    if ((saved as { version?: unknown }).version !== ROSTER_VERSION || inlinePictures) await this.persist(this.bots, this.channels);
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
  private async persist(bots: CrewBot[], channels: CrewChannel[], shared = this.shared): Promise<void> {
    // A chief that left the roster is no chief.
    if (shared.chiefId && !bots.some((bot) => bot.id === shared.chiefId)) shared = { ...shared, chiefId: null };
    // Pictures are files beside the roster; roster.json keeps their names (crew/avatar-files.ts).
    await writeJson(join(this.root, "roster.json"), { version: ROSTER_VERSION, ...shared, bots: await avatarsToFiles(this.root, bots), channels });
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
    // A new bot that works in a project folder (create_bot's cwd, a template) works there from its first message.
    if (settings.folder.kind === "project") await this.host.store.setWorkspace?.(conversation.id, settings.folder.path);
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

  /** Creates (`id` null) or edits a bot. Every caller's change reaches the window (the CLI, MCP and bots' tools too). */
  saveBot(id: string | null, value: unknown, origin: CrewChangeOrigin = { by: "you", via: "app" }): Promise<CrewBot> {
    return this.change(async () => {
      // A new bot takes the new bot defaults for whatever its maker left out (model, color, effort, approval).
      const defaults = this.shared.botDefaults;
      const given = (value ?? {}) as { model?: unknown; color?: unknown; settings?: unknown };
      const draft = checkedBot(id === null ? { ...given, model: given.model || defaults.model || given.model, color: given.color ?? defaults.color ?? given.color } : value);
      const settings = given.settings;
      if (id === null) return this.createBot(draft, {}, undefined, newBotSettings(settings, defaults));
      const current = this.bot(checkedId(id));
      const clash = this.bots.find((bot) => bot.id !== current.id && agentName(bot) === agentName(draft));
      if (clash) throw new Error(`${clash.name} already uses this name. Choose another name.`);
      // A draft without a picture keeps the bot's own.
      const updated: CrewBot = { ...current, ...draft, avatar: (value as { avatar?: unknown }).avatar === undefined ? current.avatar : draft.avatar,
        settings: checkedSettings(settings, current.settings) };
      if (updated.settings.threadLimit !== current.settings.threadLimit) queueMicrotask(() => this.scheduler?.wake());
      await this.persist(this.bots.map((bot) => bot.id === updated.id ? updated : bot), this.channels);
      await this.titled(updated.conversationId, updated.name);
      await this.recordChanges(current, updated, origin).catch(() => {});
      return copy(updated);
    }).then((saved) => { this.host.changed?.(); return saved; });
  }

  /** Tells the soul module what changed: the file mirrors the instructions, and the history lists each change. */
  private async recordChanges(before: CrewBot, after: CrewBot, origin: CrewChangeOrigin): Promise<void> {
    if (!this.soul) return;
    if (before.personality !== after.personality) {
      await this.soul.written(after);
      await this.soul.record(after.id, { ...origin, field: "instructions", summary: "Changed its standing instructions", before: before.personality });
    }
    const profile = (["name", "role", "color"] as const).filter((key) => before[key] !== after[key]);
    if (profile.length || JSON.stringify(before.avatar) !== JSON.stringify(after.avatar)) {
      await this.soul.record(after.id, { ...origin, field: "profile", summary: before.name !== after.name ? `Renamed from ${before.name} to ${after.name}` : "Changed its profile" });
    }
    if (before.model !== after.model) await this.soul.record(after.id, { ...origin, field: "model", summary: `Model set to ${after.model}`, before: before.model });
    if (JSON.stringify(before.settings) !== JSON.stringify(after.settings)) await this.soul.record(after.id, { ...origin, field: "settings", summary: "Changed its settings" });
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
   * `CREW_UNDO_MS`, unless `restoreBot` brings it back first. Its work stops at once. `confirmed`
   * deletes at once, for undoing what the app itself just created (an import).
   */
  async removeBot(id: string, confirmed = false): Promise<boolean> {
    const removed = await this.change(async () => {
      const bot = this.bot(checkedId(id));
      // A working bot is stopped by the person first (its turns, channel rounds and computer use go with
      // its work); deleting never stops it silently. The app's own undo (confirmed) is not asked.
      if (!confirmed && this.isWorking(bot)) throw new Error(`${bot.name} is working. Stop its work first, or archive it instead.`);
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
    // Undoing the app's own work (an import) leaves nothing to restore: delete now.
    if (confirmed) { clearTimeout(this.removing.get(removed.id)?.timer); await this.purge(removed.id); }
    this.host.changed?.();
    return true;
  }
  /** Whether a bot runs now: in one of its own conversations, or as the member answering in a channel. */
  isWorking(bot: CrewBot): boolean {
    const working = this.host.working;
    if (!working) return false;
    return this.conversationsOf(bot).some((conversation) => working(conversation))
      || [...this.answering].some(([conversation, speaker]) => speaker === bot.id && working(conversation));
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
    const refusal = archived ? archiveRefusal({ bots: this.bots, channels: this.channels }, bot.id) : null;
    if (refusal?.kind === "leads") throw new Error(`${bot.name} leads ${refusal.channels.map((name) => `“${name}”`).join(", ")}. Choose another lead before archiving it.`);
    if (refusal?.kind === "last") throw new Error(`${bot.name} is your only active bot. Keep at least one.`);
    await this.update({ kind: "bot", id: bot.id }, (record) => { record.archivedAt = archived ? Date.now() : null; });
    // An archived Chief of Staff is no chief: its chat starts no work to hand on.
    if (archived && this.shared.chiefId === bot.id) await this.change(() => this.persist(this.bots, this.channels, checkedShared({ chiefId: null }, this.bots, this.shared)));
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
    }).then((chat) => { this.host.changed?.(); return chat; });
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
      const { rules, groupTurnMinutes, stallMinutes, keepWarm, connectorCallMinutes, botDefaults } = (value ?? {}) as Partial<CrewSettings>;
      await this.persist(this.bots, this.channels, checkedShared({ rules, groupTurnMinutes, stallMinutes, keepWarm, connectorCallMinutes, botDefaults }, this.bots, this.shared));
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
  /** Whether a spend cap keeps this message waiting (the shell's bot, channel and app caps). */
  capped(plan: CrewRunPlan): boolean { return this.hooks?.capped?.(plan) ?? false; }
  /** Every conversation the bot answers in directly: its main conversation and threads. */
  conversationsOf(bot: CrewBot): string[] { return [bot.conversationId, ...bot.threads]; }
  /**
   * The bot whose approval level and allowlist cover this conversation: the bot of a chat or thread, and
   * in a channel the member answering now (else the lead). Teammates it delegates to work inside its run.
   */
  approver(conversationId: string): CrewBot | null {
    const chat = this.chatFor(conversationId);
    if (!chat) return null;
    if (chat.kind === "bot") return copy(this.bot(chat.id));
    const channel = this.channels.find((entry) => entry.id === chat.id);
    const id = this.answering.get(conversationId) ?? channel?.leadId;
    const bot = this.bots.find((entry) => entry.id === id);
    return bot ? copy(bot) : null;
  }

  private checkedChannel(value: unknown, current?: CrewChannel): Omit<CrewChannel, "id" | "pinned" | "unread" | "conversationId" | "createdAt" | "extensions"> {
    const draft = (value ?? {}) as Partial<CrewChannel>;
    const name = text(draft.name, 60, "Channel name");
    const leadId = this.bot(checkedId(draft.leadId)).id;
    if (!Array.isArray(draft.memberIds)) throw new Error("Choose the channel's members.");
    const memberIds = [...new Set(draft.memberIds.map((member) => this.bot(checkedId(member)).id))].filter((member) => member !== leadId);
    if (!memberIds.length) throw new Error("Add at least one member besides the lead.");
    // A cloud bot answers on its own machine: a channel's rounds would run it here, so it stays out (features/cloud).
    const cloudBot = [leadId, ...memberIds].map((id) => this.bot(id)).find((bot) => isCloudBot(bot));
    if (cloudBot) throw new Error(`${cloudBot.name} runs in the cloud and cannot be in a channel yet. Ask it from a bot's chat instead.`);
    if (memberIds.length > MAX_CHANNEL_MEMBERS) throw new Error(`A channel has at most ${MAX_CHANNEL_MEMBERS} members besides its lead.`);
    const responder = draft.responder ?? current?.responder ?? "lead";
    if (!crewResponders.includes(responder)) throw new Error("Choose who answers in the channel.");
    const folder = checkedFolder(draft.folder ?? current?.folder);
    if (current && JSON.stringify(folder) !== JSON.stringify(current.folder)) throw new Error("Change a channel's folder from its Room settings (Folder > Change).");
    return { name, leadId, memberIds, instructions: text(draft.instructions ?? current?.instructions ?? "", 4000, "Instructions", false), folder, responder };
  }

  saveChannel(id: string | null, value: unknown): Promise<CrewChannel> {
    return this.change(async () => {
      if (id !== null) {
        const current = this.channel(checkedId(id));
        // The editor sends who was in the channel when it opened: a change made meanwhile (a bot, another window) is never overwritten blind.
        const expected = (value as { expected?: unknown } | null)?.expected;
        if (expected !== undefined && !sameMembers(expected, current)) throw new Error(CREW_MEMBERS_CHANGED);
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
    }).then((saved) => { this.host.changed?.(); return saved; });
  }

  async removeChannel(id: string, confirmed = false): Promise<boolean> {
    const removed = await this.change(async () => {
      const channel = this.channel(checkedId(id));
      const files = channel.folder.kind === "project" ? "Your project files are kept." : "This deletes its private folder.";
      if (!confirmed && !await this.host.confirm(`Remove the channel “${channel.name}”?`, `This deletes the channel's group chat. ${files} Its bots and their own conversations are kept.`, "Remove channel")) return false;
      await this.scheduler?.forget({ conversationId: channel.conversationId });
      await this.host.deleteConversation(channel.conversationId);
      await this.persist(this.bots, this.channels.filter((entry) => entry.id !== channel.id));
      delete this.speakerLog[channel.conversationId];
      await writeJson(join(this.root, "speakers.json"), this.speakerLog);
      return channel;
    });
    if (removed) { await this.hooks?.removed("channel", removed); this.host.changed?.(); }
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
      // A bot's threads all work in its folder.
      const conversations = chat.kind === "bot" ? [record.conversationId, ...(record as CrewBot).threads] : [record.conversationId];
      for (const conversation of conversations) await this.host.store.setWorkspace(conversation, folder.kind === "project" ? folder.path : null);
      if (chat.kind === "bot") {
        await this.persist(this.bots.map((bot) => bot.id === record.id ? { ...bot, settings: { ...bot.settings, folder } } : bot), this.channels);
      } else {
        await this.persist(this.bots, this.channels.map((channel) => channel.id === record.id ? { ...channel, folder } : channel));
      }
      this.host.changed?.();
      return folder;
    });
  }


  /** The bot that answered a run: a channel's speaker, or the bot whose conversation it is. */
  speakerOf(conversationId: string, runId: string): string | null {
    const chat = this.chatFor(conversationId);
    if (chat?.kind === "bot") return chat.id;
    return this.speakerLog[conversationId]?.[runId] ?? null;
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
  /** Who answers a message now, and where. Throws when no one can (a missing bot, channel or thread). */
  plan(chat: CrewChat, prompt: string): CrewRunPlan {
    if (chat?.kind === "bot") {
      const { bot, conversationId } = this.thread(chat);
      const own: CrewChat = { kind: "bot", id: bot.id, ...(conversationId === bot.conversationId ? {} : { thread: conversationId }) };
      if (this.shared.chiefId !== bot.id) return { chat: own, conversationId, prompt, speaker: bot, teammates: [] };
      // The Chief of Staff hands work to every other bot that is not paused or archived, or, when the
      // crew has departments, to each department's chief (the departments feature decides).
      // Cloud bots are reached through their own machine (the cloud feature's tool), never run here as a teammate.
      const others = this.bots.filter((other) => other.id !== bot.id && other.archivedAt === null && !other.paused && !isCloudBot(other));
      const team = this.hooks?.chiefTeam?.(bot, others) ?? null;
      return team ? { chat: own, conversationId, prompt, speaker: bot, teammates: team.teammates.filter((other) => !isCloudBot(other)), chiefTeam: { departments: team.departments } }
        : { chat: own, conversationId, prompt, speaker: bot, teammates: others };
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

  /**
   * Sends a message for a bot or channel. In order: a feature may keep it (its hold), a channel's
   * rounds feature may take it (never a fork's, nor while the answering bot is paused or capped), and
   * otherwise it starts now or waits in the scheduler's queue for its bot (paused, capped, busy, at
   * its thread limit). `options.attachments` are files already in the
   * conversation's working folder; `options.model` answers on another gateway model than the bot's;
   * `options.conversationId` sends in a fork of the chat's conversation.
   */
  async send(chat: CrewChat, prompt: string, skill?: SkillRef, options: CrewSendOptions = {}): Promise<Conversation> {
    if (typeof prompt !== "string") throw new Error("Invalid message.");
    const plan: CrewRunPlan = { ...this.plan(chat, prompt), ...(skill ? { skill } : {}), origin: options.origin ?? "person" };
    if (plan.speaker.archivedAt !== null) throw new Error(`${plan.speaker.name} is archived. Restore it to send a message.`);
    if (options.conversationId !== undefined) plan.conversationId = this.forkOf(plan.conversationId, checkedId(options.conversationId));
    if (await this.hooks?.hold?.(plan)) return this.host.store.get(plan.conversationId);
    const waits = plan.speaker.paused || this.capped(plan);
    if (chat?.kind === "channel" && this.hooks?.dispatch && options.conversationId === undefined && !waits) {
      const channel = this.channel(checkedId(chat.id));
      const thread = chat.thread === undefined || chat.thread === channel.conversationId ? undefined : checkedId(chat.thread);
      if (thread !== undefined && this.chatFor(thread)?.id !== channel.id) throw new Error("This thread no longer exists.");
      // Only an explicit Steer goes into a member's running turn; an ordinary send waits for the round.
      const taken = await this.hooks.dispatch(channel, prompt, skill, thread, options.mode === "steer" ? "steer" : "queue");
      if (taken === "steered") options.outcome?.({ delivered: "steered" });
      if (taken) return this.host.store.get(thread ?? channel.conversationId);
    }
    const start = { ...(options.attachments?.length ? { attachments: options.attachments } : {}), ...(options.staged?.length ? { staged: options.staged } : {}),
      ...(options.model ? { model: options.model } : {}), ...(options.conversationId !== undefined ? { fork: true } : {}),
      ...(options.effort !== undefined ? { effort: checkedEffort(options.effort) } : {}) };
    if (!this.scheduler && start.staged) throw new Error("Attachments need the run scheduler.");
    return this.scheduler ? this.scheduler.submit(plan, skill, options, start) : this.start(plan, skill, start);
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
    if (conversationId !== channel.conversationId) await this.followChannelFolder(channel, conversationId);
    const plan: CrewRunPlan = { chat: { kind: "channel", id: channel.id, ...(conversationId === channel.conversationId ? {} : { thread: conversationId }) }, conversationId, prompt: request.prompt, speaker, channel, teammates };
    // The turn holds its member's thread slot until its run ends, so the member's own messages and other rooms see it busy.
    const release = this.scheduler?.turnStarted?.(conversationId, speaker.id);
    try {
      const conversation = await this.start(plan, request.skill, { base: { instructions: request.instructions, ...(request.delegate ? { agents: channelAgents(channel, teammates, speaker) } : {}) } });
      return { conversation, runId: conversation.runs.at(-1) ?? "" };
    } catch (error) {
      release?.();
      throw error;
    }
  }

  /**
   * A channel thread works in the channel's folder: a thread made before the folder changed is pointed at
   * the current one when its next turn starts (setFolder moves only the channel's own conversation).
   */
  private async followChannelFolder(channel: CrewChannel, conversationId: string): Promise<void> {
    if (!this.host.store.setWorkspace) return;
    const conversation = this.host.store.get(conversationId), own = this.host.store.get(channel.conversationId);
    // The channel's own conversation holds the folder as the store resolved it (a real path).
    const project = channel.folder.kind === "project" ? (own.temporary ? channel.folder.path : own.workspace) : null;
    if (project === null ? conversation.temporary : !conversation.temporary && conversation.workspace === project) return;
    await this.host.store.setWorkspace(conversationId, project);
  }

  /** The roster's own part of a run: who the speaker is, its channel or team, and the rules for every bot. */
  baseAdditions(plan: CrewRunPlan): RunAdditions {
    const base: RunAdditions = plan.channel
      ? { instructions: channelInstructions(plan.channel, plan.speaker, plan.teammates), agents: channelAgents(plan.channel, plan.teammates, plan.speaker) }
      : plan.teammates.length
        ? { instructions: chiefInstructions(plan.speaker, plan.teammates, plan.chiefTeam), agents: channelAgents(null, plan.teammates, plan.speaker) }
        : { instructions: botInstructions(plan.speaker) };
    base.instructions = [base.instructions, everyBotRules(this.shared.rules, plan.speaker)].filter(Boolean).join("\n\n");
    return base;
  }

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
    await this.start(plan, undefined, { warm: true });
  }
  /** Whether a conversation's bot keeps its prompt cache warm: its own choice, else the app's. */
  keepsWarm(conversationId: string): boolean {
    const chat = this.chatFor(conversationId);
    const bot = chat?.kind === "bot" ? this.bots.find((entry) => entry.id === chat.id) : undefined;
    if (!bot) return false;
    return bot.settings.keepWarm === "default" ? this.shared.keepWarm : bot.settings.keepWarm === "on";
  }

  /**
   * Starts a planned message now: the scheduler calls it when the message's turn comes, a channel's
   * rounds feature for each member's turn (`base`: that turn's own instructions), and keep-warm.
   */
  async start(plan: CrewRunPlan, skill?: SkillRef, options: CrewStartOptions = {}): Promise<Conversation> {
    const planned = options.base ?? this.baseAdditions(plan);
    // A member the user released reads what it missed on its next real turn, however the turn started
    // (a plain send or a channel round); the replay is forgotten once read.
    const replay = plan.channel && !options.warm ? this.holding?.replay(plan.channel.id, plan.speaker.id) : null;
    const base = replay ? { ...planned, instructions: [planned.instructions, replay].filter(Boolean).join("\n\n") } : planned;
    if (plan.channel) {
      // The speaker's run lends its tools to its teammates, so the channel gets every member's accounts.
      const chosen = new Map<string, ConnectorSelection>();
      for (const bot of [plan.speaker, ...plan.teammates]) for (const account of this.host.store.get(bot.conversationId).connectors ?? []) chosen.set(`${account.id}/${account.connectionId}`, account);
      await this.host.store.setConnectors(plan.conversationId, [...chosen.values()]);
    }
    const extra = await this.hooks?.extend(plan) ?? {};
    const byName = new Map(plan.teammates.map((bot) => [agentName(bot), { more: extra.teammateInstructions?.[bot.id], withheld: extra.teammateExcludedTools?.[bot.id] }]));
    const additions: RunAdditions = {
      ...base,
      ...(options.attachments?.length ? { attachments: options.attachments } : {}),
      ...(extra.instructions ? { instructions: `${base.instructions}\n\n${extra.instructions}` } : {}),
      ...(base.agents && (extra.teammateInstructions || extra.teammateExcludedTools) ? { agents: base.agents.map((agent) => {
        // A teammate gets its own instructions and never a tool its own settings withhold.
        const { more, withheld } = byName.get(agent.name) ?? {};
        return { ...agent, ...(more ? { systemPrompt: `${agent.systemPrompt}\n\n${more}` } : {}), ...(withheld?.length ? { excludeTools: withheld } : {}) };
      }) } : {}),
      ...(extra.rules ? { rules: extra.rules } : {}),
      ...(extra.context ? { context: extra.context } : {}),
      ...(extra.tools?.length ? { tools: extra.tools } : {}),
      ...(extra.toolPolicy ? { toolPolicy: extra.toolPolicy } : {}),
      ...(extra.media ? { media: extra.media } : {}),
      // The message's own effort wins over the bot's; the host sends it only when the model takes it.
      reasoningEffort: options.effort ?? plan.speaker.settings.reasoningEffort,
      // The bot's own backups, then the app-wide backup (Settings, Bots and chat).
      fallbackModels: [...new Set([...plan.speaker.settings.fallbackModels, ...appBackupModel() ? [appBackupModel()!] : []])].filter((model) => model !== plan.speaker.model),
      ...(options.warm ? { warm: true } : {}),
      ...(extra.gate ? { gate: extra.gate } : {}),
    };
    if (plan.channel && !options.warm) this.answering.set(plan.conversationId, plan.speaker.id);
    // The message's own model choice wins, then a feature's (voice, images), then the bot's.
    const conversation = await this.host.send(plan.conversationId, plan.prompt, options.model ?? extra.model ?? plan.speaker.model, skill, additions);
    const runId = conversation.runs.at(-1);
    if (!options.warm && plan.channel && runId && ID.test(runId)) {
      await this.change(async () => {
        (this.speakerLog[plan.conversationId] ??= {})[runId] = plan.speaker.id;
        await writeJson(join(this.root, "speakers.json"), this.speakerLog);
      });
    }
    return conversation;
  }
}

/** A message's own reasoning effort, one the gateway names. */
function checkedEffort(value: unknown): string {
  if (typeof value !== "string" || !(crewEfforts as readonly string[]).includes(value)) throw new Error("Choose one of the efforts the model offers.");
  return value;
}
