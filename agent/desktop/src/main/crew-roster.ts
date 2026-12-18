import { crewApprovalModes, crewColors, crewEfforts, crewReplyStyles, crewResponders, CREW_FEATURE_ID, MAX_FALLBACK_MODELS, MAX_THREAD_LIMIT, type CrewAvatar, type CrewBot, type CrewBotDraft, type CrewBotSettings, type CrewChannel, type CrewExtensions, type CrewFolder, type CrewRoster } from "../shared.js";

/** The roster file's current format. Every older format has a migration below. */
export const ROSTER_VERSION = 3;
/** The most threads one bot keeps besides its main conversation. */
export const MAX_THREADS = 200;
export const MAX_RULES = 4000;
export const defaultBotSettings = (): CrewBotSettings => ({ reasoningEffort: null, fallbackModels: [], threadLimit: null, replyStyle: "default", approval: "ask", folder: { kind: "private" } });
/** The roster file: bots and channels in sidebar order, and the settings every bot shares. */
export interface SavedRoster extends CrewRoster { rules: string }
/** The most teammates a lead delegates to at once; the subagent tool runs at most eight tasks per call. */
export const MAX_CHANNEL_MEMBERS = 7;
export const ID = /^[a-f\d]{8}-[a-f\d]{4}-[a-f\d]{4}-[a-f\d]{4}-[a-f\d]{12}$/;
const MAX_AVATAR = 400_000;
const MAX_EXTENSION = 200_000;

type Raw = Record<string, unknown>;
/**
 * `migrations[n]` turns a version-`n` roster into version `n + 1`. A file without a version is
 * version 1 (bots and teams, before channels). Append a migration and bump ROSTER_VERSION to
 * change the format; never edit a released one.
 */
export const rosterMigrations: Record<number, (saved: Raw) => Raw> = {
  1: (saved) => ({
    version: 2,
    bots: (saved.bots as Raw[]).map((bot) => ({ ...bot, avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, extensions: {} })),
    channels: (saved.teams as Raw[]).map((team) => ({ ...team, instructions: "", folder: { kind: "private" }, responder: "lead", pinned: false, unread: false, extensions: {} })),
  }),
  // Version 3: threads, pausing, archiving and settings on bots; sidebar order is the file's order
  // with pinned records first (as version 2 showed them); rules for every bot.
  2: (saved) => {
    const pinnedFirst = (records: Raw[]) => [...records.filter((record) => record.pinned === true), ...records.filter((record) => record.pinned !== true)];
    return {
      version: 3,
      rules: "",
      bots: pinnedFirst(saved.bots as Raw[]).map((bot) => ({ ...bot, paused: false, archivedAt: null, threads: [], settings: defaultBotSettings() })),
      channels: pinnedFirst(saved.channels as Raw[]),
    };
  },
};

/** Bring a saved roster up to the current format, or throw when it is damaged or newer than this app. */
export function migrateRoster(saved: unknown): SavedRoster {
  if (!saved || typeof saved !== "object" || Array.isArray(saved)) throw new Error("The Crew roster file is damaged. Move it aside to start a new roster.");
  let raw = saved as Raw;
  let version = raw.version === undefined ? 1 : raw.version;
  if (typeof version !== "number" || !Number.isInteger(version) || version < 1) throw new Error("The Crew roster file is damaged. Move it aside to start a new roster.");
  if (version > ROSTER_VERSION) throw new Error("The Crew roster was saved by a newer version of exp-code. Update the app to open it.");
  try {
    while (version < ROSTER_VERSION) { raw = rosterMigrations[version]!(raw); version += 1; }
  } catch { throw new Error("The Crew roster file is damaged. Move it aside to start a new roster."); }
  if (!Array.isArray(raw.bots) || !Array.isArray(raw.channels) || !raw.bots.every(isBot) || !raw.channels.every(isChannel)) {
    throw new Error("The Crew roster file is damaged. Move it aside to start a new roster.");
  }
  if (typeof raw.rules !== "string" || raw.rules.length > MAX_RULES) throw new Error("The Crew roster file is damaged. Move it aside to start a new roster.");
  return { bots: raw.bots, channels: raw.channels, rules: raw.rules };
}

export function text(value: unknown, limit: number, label: string, required = true): string {
  if (typeof value !== "string" || value.length > limit || value.includes("\0") || (required && !value.trim())) {
    throw new Error(required ? `${label} must contain between 1 and ${limit.toLocaleString()} characters.` : `${label} must be at most ${limit.toLocaleString()} characters.`);
  }
  return value.trim();
}

export function checkedAvatar(value: unknown): CrewAvatar {
  const avatar = (value ?? { kind: "initial" }) as Partial<{ kind: string; dataUrl: unknown }>;
  if (avatar.kind === "initial") return { kind: "initial" };
  if (avatar.kind === "image" && typeof avatar.dataUrl === "string" && avatar.dataUrl.length <= MAX_AVATAR
    && /^data:image\/(png|jpeg|webp);base64,[A-Za-z0-9+/]+=*$/.test(avatar.dataUrl)) return { kind: "image", dataUrl: avatar.dataUrl };
  throw new Error("Choose a PNG, JPEG or WebP picture smaller than 300 KB.");
}

export function checkedSettings(value: unknown, current: CrewBotSettings = defaultBotSettings()): CrewBotSettings {
  if (value === undefined) return current;
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid bot settings.");
  const draft = value as Partial<Record<keyof CrewBotSettings, unknown>>;
  const next = { ...current };
  if (draft.reasoningEffort !== undefined) {
    if (draft.reasoningEffort !== null && !crewEfforts.includes(draft.reasoningEffort as never)) throw new Error("Choose Auto, Low, Medium or High effort.");
    next.reasoningEffort = draft.reasoningEffort as CrewBotSettings["reasoningEffort"];
  }
  if (draft.fallbackModels !== undefined) {
    const models = draft.fallbackModels;
    if (!Array.isArray(models) || models.length > MAX_FALLBACK_MODELS) throw new Error(`Choose at most ${MAX_FALLBACK_MODELS} backup models.`);
    next.fallbackModels = [...new Set(models.map((model) => text(model, 512, "Backup model")))];
  }
  if (draft.threadLimit !== undefined) {
    const limit = draft.threadLimit;
    if (limit !== null && (typeof limit !== "number" || !Number.isInteger(limit) || limit < 1 || limit > MAX_THREAD_LIMIT)) throw new Error(`Choose from 1 to ${MAX_THREAD_LIMIT} parallel threads.`);
    next.threadLimit = limit as number | null;
  }
  if (draft.replyStyle !== undefined) {
    if (!crewReplyStyles.includes(draft.replyStyle as never)) throw new Error("Choose a reply style.");
    next.replyStyle = draft.replyStyle as CrewBotSettings["replyStyle"];
  }
  if (draft.approval !== undefined) {
    if (!crewApprovalModes.includes(draft.approval as never)) throw new Error("Choose when the bot asks before using a tool.");
    next.approval = draft.approval as CrewBotSettings["approval"];
  }
  if (draft.folder !== undefined) next.folder = checkedFolder(draft.folder);
  return next;
}

export function checkedBot(value: unknown): CrewBotDraft & { avatar: CrewAvatar } {
  const draft = (value ?? {}) as Partial<CrewBotDraft>;
  const color = draft.color;
  if (!crewColors.includes(color as CrewBot["color"])) throw new Error("Choose one of the bot colors.");
  return {
    name: text(draft.name, 40, "Name"),
    role: text(draft.role ?? "", 80, "Role", false),
    personality: text(draft.personality ?? "", 4000, "Personality", false),
    model: text(draft.model, 512, "Model"),
    color: color as CrewBot["color"],
    avatar: checkedAvatar(draft.avatar),
  };
}

export function checkedFolder(value: unknown): CrewFolder {
  const folder = (value ?? { kind: "private" }) as Partial<{ kind: string; path: unknown }>;
  if (folder.kind === "private") return { kind: "private" };
  if (folder.kind === "project" && typeof folder.path === "string" && folder.path.startsWith("/") && folder.path.length <= 4096 && !folder.path.includes("\0")) {
    return { kind: "project", path: folder.path };
  }
  throw new Error("Choose a project folder or a private folder for the channel.");
}

export function isExtensions(value: unknown): value is CrewExtensions {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  return Object.keys(value).every((key) => CREW_FEATURE_ID.test(key)) && JSON.stringify(value).length <= MAX_EXTENSION;
}

const flag = (value: unknown) => typeof value === "boolean";

function isBot(value: unknown): value is CrewBot {
  const bot = value as CrewBot;
  if (!bot || !ID.test(bot.id) || !ID.test(bot.conversationId) || !Number.isFinite(bot.createdAt)) return false;
  if (![bot.pinned, bot.hidden, bot.unread, bot.paused].every(flag) || !isExtensions(bot.extensions)) return false;
  if (bot.archivedAt !== null && !Number.isFinite(bot.archivedAt)) return false;
  if (!Array.isArray(bot.threads) || bot.threads.length > MAX_THREADS || !bot.threads.every((id) => typeof id === "string" && ID.test(id))) return false;
  try {
    checkedBot(bot);
    // The whole settings object, so a missing field is damage rather than a default.
    const settings = checkedSettings(bot.settings, bot.settings);
    return Object.keys(defaultBotSettings()).every((key) => key in bot.settings) && JSON.stringify(settings) === JSON.stringify(bot.settings);
  } catch { return false; }
}

function isChannel(value: unknown): value is CrewChannel {
  const channel = value as CrewChannel;
  if (!channel || !ID.test(channel.id) || !ID.test(channel.conversationId) || !ID.test(channel.leadId) || !Number.isFinite(channel.createdAt)) return false;
  if (typeof channel.name !== "string" || !channel.name.trim() || channel.name.length > 60) return false;
  if (typeof channel.instructions !== "string" || channel.instructions.length > 4000) return false;
  if (!crewResponders.includes(channel.responder) || ![channel.pinned, channel.unread].every(flag) || !isExtensions(channel.extensions)) return false;
  try { checkedFolder(channel.folder); } catch { return false; }
  return Array.isArray(channel.memberIds) && channel.memberIds.length <= MAX_CHANNEL_MEMBERS && channel.memberIds.every((id) => typeof id === "string" && ID.test(id));
}
