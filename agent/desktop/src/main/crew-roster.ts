import { ALLOWLIST_LIMIT, APPROVAL_LEVELS, type ApprovalLevel } from "../crew-chat-cards-types.js";
import { checkedAllowlist } from "./tool-approvals.js";
import { crewColors, crewEfforts, crewFaces, crewFinishes, crewInks, crewReplyStyles, crewResponders, crewShapes, CREW_FEATURE_ID, MAX_BLURB, MAX_FALLBACK_MODELS, MAX_SOUL_BYTES, MAX_THREAD_LIMIT, type CrewAvatar, type CrewBotDefaults, type CrewColor, type CrewThreadFolder, type CrewThreadMeta, type CrewBot, type CrewBotDraft, type CrewBotSettings, type CrewChannel, type CrewExtensions, type CrewFolder, type CrewRoster } from "../shared.js";

/** The roster file's current format. Every older format has a migration below. */
export const ROSTER_VERSION = 5;
/** The most threads one bot keeps besides its main conversation. */
export const MAX_THREADS = 200;
export const MAX_RULES = 4000;
export const MAX_FOLDERS = 50;
export const defaultBotSettings = (): CrewBotSettings => ({ reasoningEffort: null, fallbackModels: [], threadLimit: null, replyStyle: "default", approval: { level: "ask", allowlist: [] }, folder: { kind: "private" },
  checkWork: { enabled: false, checker: "model", model: null }, keepWarm: "default" });
/** Settings every bot shares, saved in the roster file. */
export interface SharedSettings { rules: string; chiefId: string | null; groupTurnMinutes: number; stallMinutes: number; keepWarm: boolean; turnLimits: Record<string, number>; connectorCallMinutes: number; botDefaults: CrewBotDefaults }
/** N-614: how long one connector tool call may run (minutes, 1 to 60) unless a custom server sets its own. */
export const CONNECTOR_CALL_MINUTES = { min: 1, max: 60, default: 10 } as const;
export const defaultShared = (): SharedSettings => ({ rules: "", chiefId: null, groupTurnMinutes: 5, stallMinutes: 20, keepWarm: true, turnLimits: {}, connectorCallMinutes: CONNECTOR_CALL_MINUTES.default,
  botDefaults: { model: null, reasoningEffort: null, color: null, approval: null } });
/** The roster file: bots and channels in sidebar order, and the settings every bot shares. */
export interface SavedRoster extends CrewRoster { shared: SharedSettings }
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
  // Version 4: thread folders and per-thread meta, check before done and cache warming; shared
  // settings (chief of staff, turn limits, cache warming) beside the rules.
  3: (saved) => ({
    version: 4,
    ...defaultShared(),
    rules: saved.rules,
    channels: saved.channels,
    bots: (saved.bots as Raw[]).map((bot) => ({ ...bot, folders: [], threadMeta: {},
      settings: { ...(bot.settings as Raw), checkWork: defaultBotSettings().checkWork, keepWarm: "default" } })),
  }),
  // Version 5: one tool approval per bot (level and command allowlist) in its settings, taking the
  // highest of its old "allow every tool" choice and the level the shell kept in its extension, and the
  // shell's exact commands.
  4: (saved) => ({
    ...saved,
    version: 5,
    bots: (saved.bots as Raw[]).map((bot) => {
      const settings = bot.settings as Raw;
      const extensions = (bot.extensions ?? {}) as Raw;
      const shell = (extensions.shell && typeof extensions.shell === "object" ? extensions.shell : {}) as Raw;
      const { approvals, commands, ...keptShell } = shell;
      // An older migration may already have written the new shape (its defaults are today's).
      const prior = settings.approval && typeof settings.approval === "object" ? settings.approval as Raw : {};
      const level = highestLevel([settings.approval === "allow" ? "full" : "ask", prior.level, approvals]);
      const allowlist = mergedAllowlist(Array.isArray(prior.allowlist) ? prior.allowlist : [], Array.isArray(commands) ? commands : []);
      const { shell: _shell, ...otherExtensions } = extensions;
      return { ...bot, settings: { ...settings, approval: { level, allowlist } },
        extensions: Object.keys(keptShell).length ? { ...otherExtensions, shell: keptShell } : otherExtensions };
    }),
  }),
};

/** The highest approval level among the values that are one (ask < edits < full). */
export function highestLevel(values: unknown[]): ApprovalLevel {
  return values.reduce<ApprovalLevel>((best, value) => APPROVAL_LEVELS.includes(value as ApprovalLevel) && APPROVAL_LEVELS.indexOf(value as ApprovalLevel) > APPROVAL_LEVELS.indexOf(best) ? value as ApprovalLevel : best, "ask");
}
/** Two allowlists as one, keeping the entries that still check out, up to the limit. */
export function mergedAllowlist(first: unknown[], second: unknown[]): string[] {
  const kept: string[] = [];
  for (const entry of [...first, ...second]) {
    if (kept.length >= ALLOWLIST_LIMIT) break;
    try { for (const checked of checkedAllowlist([entry])) if (!kept.includes(checked)) kept.push(checked); } catch { /* An entry that no longer checks out asks again. */ }
  }
  return kept;
}

/** Bring a saved roster up to the current format, or throw when it is damaged or newer than this app. */
export function migrateRoster(saved: unknown): SavedRoster {
  if (!saved || typeof saved !== "object" || Array.isArray(saved)) throw new Error("The Crew roster file is damaged. Move it aside to start a new roster.");
  let raw = saved as Raw;
  let version = raw.version === undefined ? 1 : raw.version;
  if (typeof version !== "number" || !Number.isInteger(version) || version < 1) throw new Error("The Crew roster file is damaged. Move it aside to start a new roster.");
  if (version > ROSTER_VERSION) throw new Error("The Crew roster was saved by a newer version of Exp Desktop. Update the app to open it.");
  try {
    while (version < ROSTER_VERSION) { raw = rosterMigrations[version]!(raw); version += 1; }
  } catch { throw new Error("The Crew roster file is damaged. Move it aside to start a new roster."); }
  if (!Array.isArray(raw.bots) || !Array.isArray(raw.channels) || !raw.bots.every(isBot) || !raw.channels.every(isChannel)) {
    throw new Error("The Crew roster file is damaged. Move it aside to start a new roster.");
  }
  let shared: SharedSettings;
  try { shared = checkedShared(raw, raw.bots); } catch { throw new Error("The Crew roster file is damaged. Move it aside to start a new roster."); }
  return { bots: raw.bots, channels: raw.channels, shared };
}

const minutes = (value: unknown, label: string, max = 1440) => {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 1 || value > max) throw new Error(`${label}: enter a whole number from 1 to ${max.toLocaleString()}.`);
  return value;
};
/** The shared settings of a saved roster (or a change to them), checked. */
export function checkedShared(value: unknown, bots: readonly { id: string }[], current: SharedSettings = defaultShared()): SharedSettings {
  const draft = (value ?? {}) as Partial<Record<keyof SharedSettings, unknown>>;
  const next = { ...current };
  if (draft.rules !== undefined) next.rules = text(draft.rules, MAX_RULES, "Rules for every bot", false);
  if (draft.chiefId !== undefined) {
    if (draft.chiefId !== null && !bots.some((bot) => bot.id === draft.chiefId)) throw new Error("This bot no longer exists.");
    next.chiefId = draft.chiefId as string | null;
  }
  if (draft.groupTurnMinutes !== undefined) next.groupTurnMinutes = minutes(draft.groupTurnMinutes, "Group turn limit");
  if (draft.stallMinutes !== undefined) next.stallMinutes = minutes(draft.stallMinutes, "Silent turn limit");
  if (draft.connectorCallMinutes !== undefined) next.connectorCallMinutes = minutes(draft.connectorCallMinutes, "Connector call time limit", CONNECTOR_CALL_MINUTES.max);
  if (draft.keepWarm !== undefined) {
    if (typeof draft.keepWarm !== "boolean") throw new Error("Invalid setting.");
    next.keepWarm = draft.keepWarm;
  }
  if (draft.botDefaults !== undefined) next.botDefaults = checkedBotDefaults(draft.botDefaults, next.botDefaults);
  if (draft.turnLimits !== undefined) {
    const limits = draft.turnLimits;
    if (!limits || typeof limits !== "object" || Array.isArray(limits)) throw new Error("Invalid turn limits.");
    next.turnLimits = Object.fromEntries(Object.entries(limits).filter(([id]) => ID.test(id)).map(([id, value]) => [id, minutes(value, "Turn limit")]));
  }
  return next;
}

/** A change to the new bot defaults: each field given replaces the saved one (null clears it). */
export function checkedBotDefaults(value: unknown, current: CrewBotDefaults): CrewBotDefaults {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid new bot defaults.");
  const draft = value as Partial<Record<keyof CrewBotDefaults, unknown>>;
  const next = { ...current };
  if (draft.model !== undefined) next.model = draft.model === null ? null : text(draft.model, 512, "Default model");
  if (draft.color !== undefined) {
    if (draft.color !== null && !crewColors.includes(draft.color as CrewColor)) throw new Error("Choose a color.");
    next.color = draft.color as CrewColor | null;
  }
  // Effort and approval are checked the way a bot's own settings are.
  if (draft.reasoningEffort !== undefined) next.reasoningEffort = checkedSettings({ reasoningEffort: draft.reasoningEffort }).reasoningEffort;
  if (draft.approval !== undefined) next.approval = draft.approval === null ? null : checkedSettings({ approval: draft.approval }).approval;
  return next;
}

/** A new bot's settings: what its maker gave, else the new bot defaults, else the app's own. */
export function newBotSettings(given: unknown, defaults: CrewBotDefaults): CrewBotSettings {
  const base = defaultBotSettings();
  if (defaults.reasoningEffort) base.reasoningEffort = defaults.reasoningEffort;
  if (defaults.approval) base.approval = structuredClone(defaults.approval);
  return checkedSettings(given, base);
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
    && /^data:image\/(png|jpeg|webp);base64,[A-Za-z0-9+/]+=*$/.test(avatar.dataUrl)) {
    const shape = (avatar as { shape?: unknown }).shape;
    return shape === "rounded" || shape === "square" ? { kind: "image", dataUrl: avatar.dataUrl, shape } : { kind: "image", dataUrl: avatar.dataUrl };
  }
  const shape = avatar as Partial<Record<"shape" | "face" | "ink" | "finish", unknown>>;
  if (avatar.kind === "shape" && crewShapes.includes(shape.shape as never) && crewFaces.includes(shape.face as never)
    && crewInks.includes(shape.ink as never) && crewFinishes.includes(shape.finish as never)) {
    return { kind: "shape", shape: shape.shape as never, face: shape.face as never, ink: shape.ink as never, finish: shape.finish as never };
  }
  throw new Error("Choose a PNG, JPEG or WebP picture smaller than 300 KB.");
}

/** Standing instructions: at most `MAX_SOUL_BYTES` bytes of UTF-8. */
export function soulText(value: unknown): string {
  if (typeof value !== "string" || value.includes("\0") || Buffer.byteLength(value, "utf8") > MAX_SOUL_BYTES) {
    throw new Error(`Standing instructions must be at most ${MAX_SOUL_BYTES.toLocaleString()} bytes.`);
  }
  return value.trim();
}

export function checkedSettings(value: unknown, current: CrewBotSettings = defaultBotSettings()): CrewBotSettings {
  if (value === undefined) return current;
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid bot settings.");
  const draft = value as Partial<Record<keyof CrewBotSettings, unknown>>;
  const next = { ...current };
  if (draft.reasoningEffort !== undefined) {
    if (draft.reasoningEffort !== null && !crewEfforts.includes(draft.reasoningEffort as never)) throw new Error("Choose Auto or one of the efforts the model offers.");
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
    // A partial change keeps the other half: the level alone, or the allowlist alone.
    const change = draft.approval as Partial<CrewBotSettings["approval"]> | null;
    if (!change || typeof change !== "object" || Array.isArray(change)) throw new Error("Choose when the bot asks before using a tool.");
    const level = change.level ?? next.approval.level;
    if (!APPROVAL_LEVELS.includes(level)) throw new Error("Choose when the bot asks before using a tool.");
    next.approval = { level, allowlist: change.allowlist === undefined ? next.approval.allowlist : checkedAllowlist(change.allowlist) };
  }
  if (draft.folder !== undefined) next.folder = checkedFolder(draft.folder);
  if (draft.checkWork !== undefined) {
    const check = draft.checkWork as Partial<CrewBotSettings["checkWork"]> | null;
    if (!check || typeof check !== "object") throw new Error("Invalid check before done setting.");
    const merged = { ...next.checkWork, ...check };
    if (typeof merged.enabled !== "boolean" || (merged.checker !== "model" && !(typeof merged.checker === "string" && ID.test(merged.checker)))
      || (merged.model !== null && (typeof merged.model !== "string" || !merged.model.trim() || merged.model.length > 512))) throw new Error("Invalid check before done setting.");
    next.checkWork = { enabled: merged.enabled, checker: merged.checker, model: merged.model };
  }
  if (draft.blurb !== undefined) {
    const line = typeof draft.blurb === "string" ? draft.blurb.replace(/\s+/g, " ").trim() : null;
    if (line === null || line.length > MAX_BLURB) throw new Error(`A blurb is one line of at most ${MAX_BLURB} characters.`);
    if (line) next.blurb = line; else delete next.blurb;
  }
  if (draft.keepWarm !== undefined) {
    if (!["default", "on", "off"].includes(draft.keepWarm as string)) throw new Error("Choose Same as Settings, On or Off.");
    next.keepWarm = draft.keepWarm as CrewBotSettings["keepWarm"];
  }
  return next;
}

export function checkedBot(value: unknown): CrewBotDraft & { avatar: CrewAvatar } {
  const draft = (value ?? {}) as Partial<CrewBotDraft>;
  const color = draft.color;
  if (!crewColors.includes(color as CrewBot["color"])) throw new Error("Choose one of the bot colors.");
  return {
    name: text(draft.name, 40, "Name"),
    role: text(draft.role ?? "", 80, "Role", false),
    personality: soulText(draft.personality ?? ""),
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
  if (!Array.isArray(bot.folders) || bot.folders.length > MAX_FOLDERS || !bot.folders.every(isFolder)) return false;
  if (!bot.threadMeta || typeof bot.threadMeta !== "object" || Array.isArray(bot.threadMeta) || !Object.entries(bot.threadMeta).every(([id, meta]) => ID.test(id) && isMeta(meta))) return false;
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

export function checkedFolderEntry(value: unknown): Omit<CrewThreadFolder, "id"> {
  const draft = (value ?? {}) as Partial<CrewThreadFolder>;
  const icon = typeof draft.icon === "string" ? draft.icon.trim() : "";
  if (!icon || [...icon].length > 8 || icon.length > 32) throw new Error("Choose an icon for the folder.");
  return { name: text(draft.name, 80, "Folder name"), icon };
}
function isFolder(value: unknown): value is CrewThreadFolder {
  const folder = value as CrewThreadFolder;
  try { return !!folder && ID.test(folder.id) && !!checkedFolderEntry(folder); } catch { return false; }
}
export function isMeta(value: unknown): value is CrewThreadMeta {
  const meta = value as CrewThreadMeta;
  if (!meta || typeof meta !== "object") return false;
  if (meta.folder !== undefined && !(typeof meta.folder === "string" && ID.test(meta.folder))) return false;
  if ((meta.pinned !== undefined && meta.pinned !== true) || (meta.done !== undefined && meta.done !== true)) return false;
  const snooze = meta.snooze as Record<string, unknown> | undefined;
  if (snooze === undefined) return true;
  return (Number.isFinite(snooze.until) && Object.keys(snooze).length === 1) || (snooze.untilActivity === true && Number.isFinite(snooze.since));
}
