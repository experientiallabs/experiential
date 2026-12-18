import { isLanguagePreference, type LanguagePreference } from "../../../renderer/crew/locales/index.js";

/** Which notifications a bot or channel may raise: everything, only when it needs the person, or none. */
export const notifyRules = ["all", "needs-you", "off"] as const;
export type NotifyRule = typeof notifyRules[number];
/** A spend cap's window: the local calendar day, the local calendar month, or everything so far. */
export const capPeriods = ["day", "month", "total"] as const;
export type CapPeriod = typeof capPeriods[number];
/** A limit in credits (1 credit = 1 cent of gateway usage). */
export interface SpendCap { credits: number; period: CapPeriod }

/** App-wide Crew settings, kept in `crew/shell/settings.json`. */
export interface ShellSettings {
  notifications: { enabled: boolean; sound: boolean; done: boolean; needsYou: boolean; failed: boolean; spend: boolean };
  startup: { openAtLogin: boolean; tray: boolean; closeToTray: boolean };
  power: { keepAwake: boolean; onBattery: boolean };
  language: LanguagePreference;
  /** What the bots call the person. Empty: they don't use a name. */
  userName: string;
  /** A cap on everything the bots use together. */
  appCap: SpendCap | null;
  /** Every bot is paused until resumed. */
  pausedAll: boolean;
  /** When first-run setup finished, or null while it has not. */
  onboardedAt: number | null;
}
/** What Crew's shell keeps on one bot or channel: `extensions.shell`. */
export interface ShellExtension {
  notify?: NotifyRule;
  /** A bot's own cap, or a channel's (every member's share of its runs). */
  cap?: SpendCap;
  /** Bots only: paused by the person until resumed. */
  paused?: boolean;
  /** Bots only: which of its own tool requests run without asking. Teammates it delegates to work at its level. */
  approvals?: ApprovalLevel;
  /** Bots only: shell commands it may run without asking, exactly as written. */
  commands?: string[];
}
/** ask: every tool asks once per chat. edits: file writes and edits run without asking. full: every local tool runs without asking. */
export const approvalLevels = ["ask", "edits", "full"] as const;
export type ApprovalLevel = typeof approvalLevels[number];
export const MAX_ALLOWED_COMMANDS = 100;

export const defaultSettings = (): ShellSettings => ({
  notifications: { enabled: true, sound: true, done: true, needsYou: true, failed: true, spend: true },
  startup: { openAtLogin: false, tray: true, closeToTray: false },
  power: { keepAwake: true, onBattery: false },
  language: "system",
  userName: "",
  appCap: null,
  pausedAll: false,
  onboardedAt: null,
});

/** The most a cap can be set to: a million credits. */
export const MAX_CAP_CREDITS = 1_000_000;

export function checkedCap(value: unknown): SpendCap | null {
  if (value === null || value === undefined) return null;
  const cap = value as Partial<SpendCap>;
  if (typeof cap !== "object" || typeof cap.credits !== "number" || !Number.isFinite(cap.credits) || cap.credits <= 0 || cap.credits > MAX_CAP_CREDITS) {
    throw new Error("A spend cap is a number of credits above zero.");
  }
  if (!capPeriods.includes(cap.period as CapPeriod)) throw new Error("Choose a day, a month or all time for the cap.");
  return { credits: Math.round(cap.credits * 100) / 100, period: cap.period as CapPeriod };
}

const bool = (value: unknown, fallback: boolean) => typeof value === "boolean" ? value : fallback;

/** A saved or default settings object with every field present; unknown or damaged fields take their defaults. */
export function normalizedSettings(value: unknown): ShellSettings {
  const base = defaultSettings();
  if (!value || typeof value !== "object") return base;
  const saved = value as Partial<Record<keyof ShellSettings, unknown>>;
  const group = <T extends object>(defaults: T, raw: unknown): T => {
    const source = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
    return Object.fromEntries(Object.entries(defaults).map(([key, fallback]) => [key, bool(source[key], fallback as boolean)])) as T;
  };
  let appCap: SpendCap | null = null;
  try { appCap = checkedCap(saved.appCap); } catch { appCap = null; }
  return {
    notifications: group(base.notifications, saved.notifications),
    startup: group(base.startup, saved.startup),
    power: group(base.power, saved.power),
    language: isLanguagePreference(saved.language) ? saved.language : "system",
    userName: typeof saved.userName === "string" ? saved.userName.slice(0, 60) : "",
    appCap,
    pausedAll: bool(saved.pausedAll, false),
    onboardedAt: typeof saved.onboardedAt === "number" ? saved.onboardedAt : null,
  };
}

/** A change from the renderer, checked field by field. Only the fields present change. */
export function applyChange(current: ShellSettings, change: unknown): ShellSettings {
  if (!change || typeof change !== "object" || Array.isArray(change)) throw new Error("Invalid settings.");
  const next = structuredClone(current);
  for (const [key, value] of Object.entries(change as Record<string, unknown>)) {
    switch (key) {
      case "notifications": case "startup": case "power": {
        if (!value || typeof value !== "object") throw new Error("Invalid settings.");
        const target = next[key] as unknown as Record<string, boolean>;
        for (const [field, flag] of Object.entries(value as Record<string, unknown>)) {
          if (!(field in target) || typeof flag !== "boolean") throw new Error(`Unknown setting ${key}.${field}.`);
          target[field] = flag;
        }
        break;
      }
      case "language":
        if (!isLanguagePreference(value)) throw new Error("Choose a language Crew ships.");
        next.language = value;
        break;
      case "userName":
        if (typeof value !== "string" || value.length > 60) throw new Error("A name has at most 60 characters.");
        next.userName = value.replace(/[\p{Cc}\p{Cf}]/gu, " ").trim();
        break;
      case "appCap": next.appCap = checkedCap(value); break;
      case "pausedAll":
        if (typeof value !== "boolean") throw new Error("Invalid settings.");
        next.pausedAll = value;
        break;
      default: throw new Error(`Unknown setting ${key}.`);
    }
  }
  return next;
}

/** A bot's or channel's shell data, read leniently from its extension. */
export function extensionOf(value: unknown): ShellExtension {
  if (!value || typeof value !== "object") return {};
  const raw = value as Record<string, unknown>;
  const result: ShellExtension = {};
  if (notifyRules.includes(raw.notify as NotifyRule)) result.notify = raw.notify as NotifyRule;
  try { const cap = checkedCap(raw.cap); if (cap) result.cap = cap; } catch { /* a damaged cap is dropped */ }
  if (raw.paused === true) result.paused = true;
  if (approvalLevels.includes(raw.approvals as ApprovalLevel) && raw.approvals !== "ask") result.approvals = raw.approvals as ApprovalLevel;
  if (Array.isArray(raw.commands)) {
    const commands = raw.commands.filter((command): command is string => typeof command === "string" && command.trim().length > 0 && command.length <= 2000).slice(0, MAX_ALLOWED_COMMANDS);
    if (commands.length) result.commands = commands;
  }
  return result;
}
