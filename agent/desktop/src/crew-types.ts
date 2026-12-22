import type { ConnectorId, Conversation, SkillRef, ToolSensitivity } from "./shared.js";
import type { ApprovalLevel } from "./crew-chat-cards-types.js";

export const crewColors = ["green", "blue", "violet", "amber", "rose", "slate", "teal", "coral", "cyan", "pink", "lime", "indigo"] as const;
export type CrewColor = typeof crewColors[number];
/** The procedural looks a bot can wear: a shape with a small face, on the bot's color. */
export const crewShapes = ["round", "square", "drop", "hex", "star", "cloud", "leaf", "spark", "stack", "orbit"] as const;
export type CrewShape = typeof crewShapes[number];
/** A shape's resting expression. */
export const crewFaces = ["calm", "happy", "curious", "focused", "sleepy", "wink"] as const;
export type CrewFace = typeof crewFaces[number];
/** The face's ink: the default for the color, or always light or dark. */
export const crewInks = ["auto", "light", "dark"] as const;
export type CrewInk = typeof crewInks[number];
/** How a shape is filled: flat color, a soft two-tone, or an outline. */
export const crewFinishes = ["flat", "soft", "line"] as const;
export type CrewFinish = typeof crewFinishes[number];
/** A picture is cropped to a circle (the default), a rounded square or a square. */
export type CrewAvatarShape = "circle" | "rounded" | "square";
/** How a bot is drawn: its initial on its color, a small picture, or a shape with a face. */
export type CrewAvatar =
  | { kind: "initial" }
  | { kind: "image"; dataUrl: string; shape?: CrewAvatarShape }
  | { kind: "shape"; shape: CrewShape; face: CrewFace; ink: CrewInk; finish: CrewFinish };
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
  /** Folders the bot's threads are filed in, in the user's order. */
  folders: CrewThreadFolder[];
  /** Per-thread folder and snooze, by conversation id. */
  threadMeta: Record<string, CrewThreadMeta>;
  settings: CrewBotSettings;
  createdAt: number;
  extensions: CrewExtensions;
}
/** Reasoning efforts a bot can ask its model for; `null` in settings leaves it to the model. */
/** Every effort a gateway route may advertise; a bot is offered the ones its model takes (`model-efforts.ts`). */
export const crewEfforts = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "persistent"] as const;
export type CrewEffort = typeof crewEfforts[number];
/** How long a bot's answers are. */
export const crewReplyStyles = ["default", "brief", "detailed"] as const;
export type CrewReplyStyle = typeof crewReplyStyles[number];
/**
 * A bot's tool approval, the one place it lives: the chip under the message box and the bot settings
 * panel both edit it. `ask`: a tool's first use in each conversation waits for the user; `edits`: file
 * changes run without asking; `full`: every tool runs without asking. Commands on `allowlist` run
 * without asking at any level. The bot's chats and threads use it, a channel uses its answering bot's,
 * and teammates a bot delegates to work at its level. Saved "Always allow" grants are per-tool
 * exceptions beside it.
 */
export interface CrewApproval { level: ApprovalLevel; allowlist: string[] }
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
  approval: CrewApproval;
  /** Where the bot's new threads work: its own private folder or a project folder of the user's. */
  folder: CrewFolder;
  /** Another AI checks each finished answer against the request before it counts as done. */
  checkWork: CrewCheckWork;
  /** Keep the model's prompt cache warm on idle threads with a big context: the app default, on or off. */
  keepWarm: "default" | "on" | "off";
  /** One line about the bot (at most `MAX_BLURB` characters), shown with it in rosters and to other bots. */
  blurb?: string;
}
export const MAX_BLURB = 140;
/** Check before done: up to `CHECK_WORK_ROUNDS` checks and `CHECK_WORK_FIXES` fixes per answer. */
export interface CrewCheckWork {
  enabled: boolean;
  /** `model`: the bot's own check thread on `model`; otherwise the id of the bot that checks. */
  checker: "model" | string;
  /** The model a `model` checker runs on; null uses the bot's first backup model, else its own. */
  model: string | null;
}
export const CHECK_WORK_ROUNDS = 3;
export const CHECK_WORK_FIXES = 2;
/** A folder of a bot's threads. */
export interface CrewThreadFolder { id: string; name: string; icon: string }
/** The icons a thread folder offers, by name (the sidebar draws each; a bot's chat_folders picks one). */
export const CREW_FOLDER_ICONS = ["folder", "case", "home", "inbox", "bulb", "rocket", "palette", "flask", "book", "sprout", "star", "wrench"] as const;
/** A snoozed thread leaves the sidebar until a time, or until something new happens in it. */
export type CrewSnooze = { until: number } | { untilActivity: true; since: number };
/**
 * What the user set on one thread of a bot: its folder and snooze, whether it is pinned (first in its
 * list) and whether it is done (it leaves the open list until something new happens in it).
 */
export interface CrewThreadMeta { folder?: string; snooze?: CrewSnooze; pinned?: true; done?: true }
/** Settings for every bot. */
export interface CrewSettings {
  /** Rules every bot reads before each message, beside its own instructions. */
  rules: string;
  /** The parallel thread limit a bot without its own uses: min(16, max(3, memory / 2 GB)). */
  defaultThreadLimit: number;
  /** The bot that coordinates the others from its own chat, or null. */
  chiefId: string | null;
  /** A channel turn stops when no bot makes progress for this long (1 to 1,440 minutes; default 5). */
  groupTurnMinutes: number;
  /** Any turn that stays silent this long is stopped (a running tool may be silent for longer). */
  stallMinutes: number;
  /** Whether idle threads with a big context keep the model's prompt cache warm by default. */
  keepWarm: boolean;
  /** Per-conversation turn limits in minutes, overriding `groupTurnMinutes`. */
  turnLimits: Record<string, number>;
  /** N-614: how long one connector tool call may run, in minutes (1 to 60; default 10), unless a custom server sets its own. */
  connectorCallMinutes: number;
  /** What a new bot starts with when its maker does not say (null: the app's own default). */
  botDefaults: CrewBotDefaults;
}
/**
 * Settings > New bot defaults: the model, effort, color and approval (level and command allowlist) a
 * new bot takes for each field the editor, a starter, a template or a caller leaves unset.
 */
export interface CrewBotDefaults {
  model: string | null;
  reasoningEffort: CrewEffort | null;
  color: CrewColor | null;
  approval: { level: ApprovalLevel; allowlist: string[] } | null;
}
export const MAX_SOUL_BYTES = 24_000;
/** A bot's standing instructions as a file: `SOUL.md`, mirrored both ways. */
export interface CrewSoul {
  path: string;
  /** The file's text when it was edited outside the app and differs from the saved instructions. */
  conflict: string | null;
  /** Changes when the saved instructions change; undo and file choices name the revision they apply to. */
  revision: string;
}
/** One change to a bot, newest first in `botHistory`. Instruction and model changes can be undone. */
/** Who made a change to a bot and through what: "you" or a bot's id; the app, a bot's tool, or the command line and MCP. */
export interface CrewChangeOrigin { by: string; via: "app" | "tool" | "control" }
export interface CrewBotChange {
  id: string; at: number; summary: string; field: "instructions" | "profile" | "model" | "settings"; undoable: boolean;
  /** Absent on changes saved before it was kept: the person, in the app. */
  by?: string; via?: CrewChangeOrigin["via"];
}
/** One section of what a bot reads before each message. */
export interface CrewPromptSection { label: string; text: string }
/** A message found by search. `match` is the span of the first match inside `snippet`. */
export interface CrewSearchHit {
  conversationId: string;
  runId: string;
  /** Who said it: the user, the bot, or a tool the bot used (by name). */
  kind: "user" | "bot" | "tool";
  snippet: string;
  match: [number, number];
  at: number;
  chat: CrewChat | null;
  /** The conversation's title. */
  title: string;
}
export interface CrewSearchResult { hits: CrewSearchHit[]; more: boolean }
/**
 * What waits for the user or happened while they were away. `asked` (a bot's question), `approval`
 * (a tool waiting for OK), `messaged` (a bot wrote to the user), `failed` (a turn needs a look) count
 * as needing the user; `finished` is activity.
 */
export type CrewInboxKind = "asked" | "approval" | "messaged" | "failed" | "finished";
export interface CrewInboxItem {
  id: string;
  kind: CrewInboxKind;
  chat: CrewChat;
  conversationId: string;
  botId: string;
  headline: string;
  text: string;
  /** For `asked`: the choices the bot offered. For `approval`: the review id is `reviewId`. */
  options?: string[];
  reviewId?: string;
  /** For `approval`: which tool asks and from where, for the card's mark (never shown as text). */
  request?: { provider: string; tool: string; sensitive?: ToolSensitivity };
  /** For `asked`: what the bot wrote in that turn just before the question (a routine's report), shown above it. */
  context?: string;
  /** For `failed`: the runner's error code, so the window says what went wrong in its own language. */
  code?: string;
  at: number;
  read: boolean;
  done: boolean;
}
/** A local place: a folder on this computer where bots work. The private place is the app's own folders. */
export interface CrewPlace { id: string; kind: "private" | "project"; path: string | null; name: string; color: CrewColor | null }
export interface CrewPlaces { places: CrewPlace[]; /** One sidebar list of every place's bots, or the open place's only. */ together: boolean }
/** A channel member the user stopped; its addressed messages wait for it (at most 20). */
export interface CrewHold { botId: string; since: number; messages: string[] }
/** How a message sent while its conversation works is handled. */
export type CrewSendMode = "queue" | "steer" | "restart";
export interface CrewSendOptions {
  mode?: CrewSendMode;
  /** The same id sent twice starts the message once (a retried send). */
  sendId?: string;
}
/**
 * Why a message waits instead of starting: its bot is paused, its bot or channel reached a spend cap,
 * the person stopped the conversation (its queue waits for the next send or Send next), its
 * conversation is still answering (turns of one conversation never overlap), or its bot already runs
 * as many threads as its limit allows.
 */
export type CrewQueueReason = "paused" | "cap" | "stopped" | "busy" | "limit" | "failed";
/** A file staged for a message in the app's private staging folder; copied into the conversation's folder when the message starts. */
export interface CrewStagedFile {
  /** Staging id, from the chat's `stageFiles`, `stageBytes` or `stagePaste`. */
  id: string;
  name: string;
  bytes: number;
  /** `image/png`, `text/plain`, ... as sniffed from the name. */
  mimeType: string;
  /** A pasted block of text: its line count, for the chip. */
  lines?: number;
  /** A small preview of an image (data URL), for the chip. */
  thumbnail?: string;
}
/** A message waiting to start. Saved, so it survives Stop and a restart. */
export interface CrewQueueItem {
  id: string;
  chat: CrewChat;
  conversationId: string;
  /** The bot that will answer (a channel's speaker is chosen again when the message starts). */
  botId: string;
  prompt: string;
  skill?: SkillRef;
  /** Files attached to the message, relative to the conversation's working folder. */
  attachments?: string[];
  /** The gateway model the message asked for instead of the bot's own. */
  model?: string;
  /** The reasoning effort the message asked for instead of the bot's own. */
  effort?: string;
  /** The message goes to a fork of the chat's conversation (`conversationId`). */
  fork?: boolean;
  /** Staged files (the chat's attachment chips), delivered into the conversation's folder when the message starts. */
  staged?: CrewStagedFile[];
  reason: CrewQueueReason;
  /** `feature`: sent by an automation or another feature, not a person; a person's waiting messages start before it. */
  origin?: "feature";
  /** For `failed`: why the message could not start. */
  problem?: string;
  since: number;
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
export type CrewBotDraft = Pick<CrewBot, "name" | "role" | "personality" | "model" | "color"> & { avatar?: CrewAvatar; settings?: Partial<CrewBotSettings> };
/** One change to a bot, saved as it is made (bot settings save each field on its own). */
export type CrewBotPatch = Partial<Pick<CrewBot, "name" | "role" | "personality" | "model" | "color" | "avatar">> & { settings?: Partial<CrewBotSettings> };
export type CrewChannelDraft = Pick<CrewChannel, "name" | "leadId" | "memberIds"> & Partial<Pick<CrewChannel, "instructions" | "folder" | "responder">> & {
  /** Who was in the channel when the editor opened: the save is refused (CREW_MEMBERS_CHANGED) when that changed meanwhile. */
  expected?: Pick<CrewChannel, "leadId" | "memberIds">;
};
/** The refusal of a channel save whose members changed while the person edited them. */
export const CREW_MEMBERS_CHANGED = "Members changed while you edited. Review and save again.";
export type CrewChatKind = "bot" | "channel";
/** A bot or channel; `thread` names one of its other conversations (a bot's thread, or a channel's thread kept by the rooms feature) (its main one when absent). */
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
/** Stop all work signals each runner this soon after asking it to stop (a single Stop waits 8 s for the runner to finish its step). */
export const CREW_STOP_ALL_GRACE_MS = 1500;
/** A Crew feature id, which also names its IPC channels (`desktop:crew-<feature>:<name>`) and data folder. */
export const CREW_FEATURE_ID = /^[a-z][a-z0-9]{0,23}(?:-[a-z0-9]{1,23}){0,2}$/;
/** The name of one handler of a Crew feature. */
export const CREW_HANDLER_NAME = /^[a-z][a-zA-Z0-9-]{0,47}$/;
/** Crew actions; available only when the app runs the Crew variant. */
export interface CrewApi {
  roster(): Promise<CrewRoster>;
  /** A roster file that did not read at launch: where it was moved and the newest dated copy that reads; null when the roster read. */
  rosterRecovery(): Promise<{ copy: { name: string; at: number; bots: number; channels: number } | null } | null>;
  /** Restores the offered dated copy, or (null) keeps the new empty roster; either way the offer is answered. */
  answerRosterRecovery(name: string | null): Promise<CrewRoster>;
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
  /** Where a bot or channel works from now on: a project folder or its private folder. */
  setFolder(chat: CrewChat, folder: CrewFolder): Promise<CrewFolder>;
  send(chat: CrewChat, prompt: string, skill?: SkillRef, options?: CrewSendOptions): Promise<Conversation>;
  /** Messages of every conversation (or one), newest first, at most `limit` (1 to 100, default 40). */
  search(query: string, options?: { limit?: number; conversationId?: string }): Promise<CrewSearchResult>;
  saveFolder(botId: string, folder: { id?: string; name: string; icon: string }): Promise<CrewThreadFolder>;
  removeFolder(botId: string, folderId: string): Promise<void>;
  /** Moves a folder `by` places (negative: up), clamped to the bot's folder list. */
  moveFolder(botId: string, folderId: string, by: number): Promise<void>;
  /** Files a thread in a folder (null: no folder) and snoozes it (null: stop snoozing). */
  setThreadMeta(chat: CrewChat, meta: { folder?: string | null; snooze?: CrewSnooze | null; pinned?: boolean; done?: boolean }): Promise<void>;
  archiveThreads(chats: CrewChat[]): Promise<number>;
  /** Deletes several threads after one confirmation; resolves to how many were deleted. */
  deleteThreads(chats: CrewChat[]): Promise<number>;
  /** Titles threads by their content through the gateway; resolves to how many were renamed. */
  nameThreads(chats: CrewChat[]): Promise<number>;
  inbox(): Promise<CrewInboxItem[]>;
  inboxRead(id: string, read: boolean): Promise<void>;
  inboxReadAll(): Promise<void>;
  inboxDone(id: string): Promise<void>;
  places(): Promise<CrewPlaces>;
  /** Adds a project folder the user chooses; null when they cancel. */
  addPlace(): Promise<CrewPlace | null>;
  savePlace(id: string, change: { name?: string; color?: CrewColor | null }): Promise<CrewPlace>;
  /** Forgets a project folder (its files stay); bots working there move to their private folders. */
  removePlace(id: string): Promise<boolean>;
  setPlacesTogether(together: boolean): Promise<void>;
  holds(channelId: string): Promise<CrewHold[]>;
  /** Stops one member of a channel (its turn there ends) or lets it answer again. */
  hold(channelId: string, botId: string, held: boolean): Promise<void>;
  saveCrewSettings(change: Partial<Pick<CrewSettings, "groupTurnMinutes" | "stallMinutes" | "keepWarm" | "botDefaults">>): Promise<CrewSettings>;
  /** A conversation's own turn limit in minutes; null returns it to the group default. */
  setTurnLimit(conversationId: string, minutes: number | null): Promise<void>;
  setChief(botId: string | null): Promise<void>;
  soul(botId: string): Promise<CrewSoul>;
  /** Resolves an outside edit of SOUL.md: use the file, or keep the saved instructions (and rewrite the file). */
  resolveSoul(botId: string, use: "file" | "saved", revision: string): Promise<CrewSoul>;
  revealSoul(botId: string): Promise<void>;
  botHistory(botId: string): Promise<CrewBotChange[]>;
  /** Restores the instructions from before a change, if they have not changed since `revision`. */
  undoChange(botId: string, changeId: string, revision: string): Promise<void>;
  promptPreview(botId: string): Promise<CrewPromptSection[]>;
  /** Stops a bot's work: every running turn of its threads and its turns in channels. Waiting messages stay. */
  stopBot(id: string): Promise<void>;
  /** Stops every bot's work now (turns and channel rounds); no bot is paused and waiting messages stay. Resolves to how many runs stopped. */
  stopAll(): Promise<number>;
  /** Calls the handler a Crew feature's host module registered (`desktop:crew-<feature>:<name>`). */
  invoke(feature: string, name: string, ...args: unknown[]): Promise<unknown>;
}
