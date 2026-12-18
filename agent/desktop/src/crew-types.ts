import type { ConnectorId, Conversation, SkillRef } from "./shared.js";

export const crewColors = ["green", "blue", "violet", "amber", "rose", "slate"] as const;
export type CrewColor = typeof crewColors[number];
/** How a bot is drawn: its initial on its color, or a small picture. */
/** A picture is cropped to a circle (the default), a rounded square or a square. */
export type CrewAvatarShape = "circle" | "rounded" | "square";
export type CrewAvatar = { kind: "initial" } | { kind: "image"; dataUrl: string; shape?: CrewAvatarShape };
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
  /** The bot's direct-message conversation; its chat skills are the bot's skills. */
  conversationId: string;
  createdAt: number;
  extensions: CrewExtensions;
}
/**
 * Who answers a message in a channel. `lead`: the lead, who delegates to the others. `everyone`:
 * every member in turn. `mentioned`: only the members named with @ (nobody otherwise). `auto`: the
 * members named with @, else the member a small routing model picks, else the lead.
 */
export const crewResponders = ["lead", "everyone", "mentioned", "auto"] as const;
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
export type CrewBotDraft = Pick<CrewBot, "name" | "role" | "personality" | "model" | "color"> & { avatar?: CrewAvatar };
export type CrewChannelDraft = Pick<CrewChannel, "name" | "leadId" | "memberIds"> & Partial<Pick<CrewChannel, "instructions" | "folder" | "responder">>;
export type CrewChatKind = "bot" | "channel";
/** A bot or channel; `thread` names one of its other conversations (its main one when absent). */
export type CrewChat = { kind: CrewChatKind; id: string; thread?: string };
/** Sidebar flags the user sets on a bot or a channel. `hidden` applies to bots. */
export interface CrewFlags { pinned?: boolean; hidden?: boolean }
/** The name a bot goes by when its lead delegates to it or a message mentions it: lowercase words joined by hyphens. */
export function crewAgentName(bot: Pick<CrewBot, "name">): string {
  const slug = bot.name.normalize("NFKD").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  return slug || "bot";
}
/** A Crew feature id, which also names its IPC channels (`desktop:crew-<feature>:<name>`) and data folder. */
export const CREW_FEATURE_ID = /^[a-z][a-z0-9]{0,23}(?:-[a-z0-9]{1,23}){0,2}$/;
/** The name of one handler of a Crew feature. */
export const CREW_HANDLER_NAME = /^[a-z][a-zA-Z0-9-]{0,47}$/;
/** Crew actions; available only when the app runs the Crew variant. */
export interface CrewApi {
  roster(): Promise<CrewRoster>;
  saveBot(id: string | null, draft: CrewBotDraft): Promise<CrewBot>;
  /** A new bot with the same profile, skills and connectors, and an empty conversation. */
  duplicateBot(id: string): Promise<CrewBot>;
  removeBot(id: string): Promise<boolean>;
  saveChannel(id: string | null, draft: CrewChannelDraft): Promise<CrewChannel>;
  removeChannel(id: string): Promise<boolean>;
  setFlags(chat: CrewChat, flags: CrewFlags): Promise<void>;
  markRead(chat: CrewChat): Promise<void>;
  /** Which bot answered each run of a channel, by run id. */
  speakers(channelId: string): Promise<Record<string, string>>;
  setConnectors(botId: string, connectors: ConnectorId[]): Promise<Conversation>;
  /** Where a bot or channel works from now on: a project folder or its private folder. */
  setFolder(chat: CrewChat, folder: CrewFolder): Promise<CrewFolder>;
  send(chat: CrewChat, prompt: string, skill?: SkillRef): Promise<Conversation>;
  /** Calls the handler a Crew feature's host module registered (`desktop:crew-<feature>:<name>`). */
  invoke(feature: string, name: string, ...args: unknown[]): Promise<unknown>;
}
