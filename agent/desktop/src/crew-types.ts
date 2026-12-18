import type { ConnectorId, Conversation, SkillRef } from "./shared.js";

export const crewColors = ["green", "blue", "violet", "amber", "rose", "slate"] as const;
export type CrewColor = typeof crewColors[number];
/** How a bot is drawn: its initial on its color, or a small picture. */
export type CrewAvatar = { kind: "initial" } | { kind: "image"; dataUrl: string };
/**
 * Data Crew features keep on a bot or a channel, by feature id. Each feature owns its own key and
 * its value's shape; the roster stores it verbatim and never reads it. Voice settings, for example,
 * belong in `extensions.voice` of the voice feature.
 */
export type CrewExtensions = Record<string, unknown>;
/** A persistent named agent: its own personality, model, skills, connectors and conversation. */
export interface CrewBot {
  id: string;
  name: string;
  /** One line, such as "Researcher"; a channel's lead reads it to choose whom to delegate to. */
  role: string;
  /** Standing instructions: who the bot is and how it works. */
  personality: string;
  model: string;
  color: CrewColor;
  avatar: CrewAvatar;
  /** Pinned bots come first in the sidebar. */
  pinned: boolean;
  /** Hidden bots leave the sidebar but keep working in their channels. */
  hidden: boolean;
  /** A reply arrived since the user last opened the chat. */
  unread: boolean;
  /** Paused bots start no work: their messages wait until the bot is resumed. */
  paused: boolean;
  /** When the bot was archived: it leaves the sidebar and starts no work until it is restored. */
  archivedAt: number | null;
  /** The bot's main conversation; its chat skills are the bot's skills. */
  conversationId: string;
  /** The bot's other conversations (threads), newest last. Each runs on its own, beside the others. */
  threads: string[];
  settings: CrewBotSettings;
  createdAt: number;
  extensions: CrewExtensions;
}
/** Reasoning efforts a bot can ask its model for; `null` in settings leaves it to the model. */
export const crewEfforts = ["low", "medium", "high"] as const;
export type CrewEffort = typeof crewEfforts[number];
/** How long a bot's answers are. */
export const crewReplyStyles = ["default", "brief", "detailed"] as const;
export type CrewReplyStyle = typeof crewReplyStyles[number];
/** `ask`: a tool's first use in each conversation waits for the user. `allow`: every tool runs without asking. */
export const crewApprovalModes = ["ask", "allow"] as const;
export type CrewApprovalMode = typeof crewApprovalModes[number];
/** The most parallel threads one bot may run. */
export const MAX_THREAD_LIMIT = 16;
/** The most backup models a bot tries when its model is unavailable. */
export const MAX_FALLBACK_MODELS = 3;
/** How a bot works: model behavior, limits and permissions. */
export interface CrewBotSettings {
  reasoningEffort: CrewEffort | null;
  /** Models tried in order when the bot's own model is unavailable (overloaded, down or rate limited). */
  fallbackModels: string[];
  /** How many of the bot's threads run at once (1 to 16); null uses the app's default. */
  threadLimit: number | null;
  replyStyle: CrewReplyStyle;
  approval: CrewApprovalMode;
  /** Where the bot's new threads work: its own private folder or a project folder of the user's. */
  folder: CrewFolder;
}
/** Settings for every bot. */
export interface CrewSettings {
  /** Rules every bot reads before each message, beside its own instructions. */
  rules: string;
  /** The parallel thread limit a bot without its own uses: min(16, max(3, memory / 2 GB)). */
  defaultThreadLimit: number;
}
/**
 * Why a message waits instead of starting: its bot is paused, its conversation is still answering
 * (turns of one conversation never overlap), or its bot already runs as many threads as its limit allows.
 */
export type CrewQueueReason = "paused" | "busy" | "limit" | "failed";
/** A message waiting to start. Saved, so it survives Stop and a restart. */
export interface CrewQueueItem {
  id: string;
  chat: CrewChat;
  conversationId: string;
  /** The bot that will answer (a channel's speaker is chosen again when the message starts). */
  botId: string;
  prompt: string;
  skill?: SkillRef;
  reason: CrewQueueReason;
  /** For `failed`: why the message could not start. */
  problem?: string;
  since: number;
}
/**
 * Who answers a message in a channel. `lead`: the lead, who delegates to the others. `mentioned`:
 * the first member named with @, else the lead. `auto`: the member named with @, else the member
 * who answered last, else the lead.
 */
export const crewResponders = ["lead", "mentioned", "auto"] as const;
export type CrewResponder = typeof crewResponders[number];
/** Where a channel's bots work: a project folder of the user's, or a private folder of the app's. */
export type CrewFolder = { kind: "private" } | { kind: "project"; path: string };
/** A group chat of bots with a lead, shared instructions and its own working folder. */
export interface CrewChannel {
  id: string;
  name: string;
  leadId: string;
  memberIds: string[];
  /** Instructions every member reads in this channel, beside its own personality. */
  instructions: string;
  /** Fixed when the channel is created: its conversation works in this folder. */
  folder: CrewFolder;
  responder: CrewResponder;
  pinned: boolean;
  unread: boolean;
  conversationId: string;
  createdAt: number;
  extensions: CrewExtensions;
}
export interface CrewRoster { bots: CrewBot[]; channels: CrewChannel[] }
export type CrewBotDraft = Pick<CrewBot, "name" | "role" | "personality" | "model" | "color"> & { avatar?: CrewAvatar; settings?: Partial<CrewBotSettings> };
/** One change to a bot, saved as it is made (bot settings save each field on its own). */
export type CrewBotPatch = Partial<Pick<CrewBot, "name" | "role" | "personality" | "model" | "color" | "avatar">> & { settings?: Partial<CrewBotSettings> };
export type CrewChannelDraft = Pick<CrewChannel, "name" | "leadId" | "memberIds"> & Partial<Pick<CrewChannel, "instructions" | "folder" | "responder">>;
export type CrewChatKind = "bot" | "channel";
/** A bot or channel; `thread` names one of a bot's other conversations (its main one when absent). */
export type CrewChat = { kind: CrewChatKind; id: string; thread?: string };
/** Where a moved record goes: before or after another of the same kind. */
export interface CrewMove { kind: CrewChatKind; id: string; target: string; edge: "before" | "after" }
/** Sidebar flags the user sets on a bot or a channel. `hidden` and `paused` apply to bots. */
export interface CrewFlags { pinned?: boolean; hidden?: boolean; unread?: boolean; paused?: boolean }
/** The name a bot goes by when its lead delegates to it or a message mentions it: lowercase words joined by hyphens. */
export function crewAgentName(bot: Pick<CrewBot, "name">): string {
  const slug = bot.name.normalize("NFKD").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  return slug || "bot";
}
/** How long a removed bot can be brought back. */
export const CREW_UNDO_MS = 6000;
/** A Crew feature id, which also names its IPC channels (`desktop:crew-<feature>:<name>`) and data folder. */
export const CREW_FEATURE_ID = /^[a-z][a-z0-9]{0,23}(?:-[a-z0-9]{1,23}){0,2}$/;
/** The name of one handler of a Crew feature. */
export const CREW_HANDLER_NAME = /^[a-z][a-zA-Z0-9-]{0,47}$/;
/** Crew actions; available only when the app runs the Crew variant. */
export interface CrewApi {
  roster(): Promise<CrewRoster>;
  saveBot(id: string | null, draft: CrewBotDraft): Promise<CrewBot>;
  /** Saves one change to a bot: a field of its profile or of its settings. */
  patchBot(id: string, patch: CrewBotPatch): Promise<CrewBot>;
  /** A new bot with the same profile, skills and connectors, and an empty conversation. */
  duplicateBot(id: string): Promise<CrewBot>;
  /**
   * Deletes a bot after a short delay (`CREW_UNDO_MS`) during which `restoreBot` brings it back
   * with its conversations. Resolves when the bot has left the roster; false when it cannot go.
   */
  removeBot(id: string): Promise<boolean>;
  /** Undoes a removal that has not finished yet. */
  restoreBot(id: string): Promise<boolean>;
  /** Archives a bot (it leaves the sidebar and starts no work) or restores it. */
  archiveBot(id: string, archived: boolean): Promise<void>;
  /** Pauses or resumes every bot. */
  pauseAll(paused: boolean): Promise<void>;
  /** Moves a bot or channel before or after another in the sidebar. */
  move(move: CrewMove): Promise<void>;
  /** A new conversation with a bot; `folder` overrides the bot's working folder. */
  newThread(botId: string, folder?: CrewFolder): Promise<CrewChat>;
  renameThread(chat: CrewChat, title: string): Promise<void>;
  /** Makes one of a bot's threads its main conversation. */
  setMainThread(chat: CrewChat): Promise<void>;
  archiveThread(chat: CrewChat, archived: boolean): Promise<void>;
  deleteThread(chat: CrewChat): Promise<boolean>;
  settings(): Promise<CrewSettings>;
  saveSettings(settings: Pick<CrewSettings, "rules">): Promise<CrewSettings>;
  /** Messages waiting to start, oldest first. */
  queue(): Promise<CrewQueueItem[]>;
  /** Withdraws a waiting message. */
  cancelQueued(id: string): Promise<void>;
  /** Hands a waiting message to its conversation's running turn now (or starts it, when nothing runs). */
  steerQueued(id: string): Promise<void>;
  /** Tries a message that failed to start again. */
  retryQueued(id: string): Promise<void>;
  saveChannel(id: string | null, draft: CrewChannelDraft): Promise<CrewChannel>;
  removeChannel(id: string): Promise<boolean>;
  setFlags(chat: CrewChat, flags: CrewFlags): Promise<void>;
  markRead(chat: CrewChat): Promise<void>;
  /** Which bot answered each run of a channel, by run id. */
  speakers(channelId: string): Promise<Record<string, string>>;
  setConnectors(botId: string, connectors: ConnectorId[]): Promise<Conversation>;
  send(chat: CrewChat, prompt: string, skill?: SkillRef): Promise<Conversation>;
  /** Stops a bot's work: every running turn of its threads and its turns in channels. Waiting messages stay. */
  stopBot(id: string): Promise<void>;
  /** Calls the handler a Crew feature's host module registered (`desktop:crew-<feature>:<name>`). */
  invoke(feature: string, name: string, ...args: unknown[]): Promise<unknown>;
}
