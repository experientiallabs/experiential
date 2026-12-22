/** Crew's appearance preferences: plain data, checked at the boundary. */

export const THEMES = ["default", "graphite", "paper", "contrast", "custom"] as const;
export type ThemeId = typeof THEMES[number];
export const CHAT_WIDTHS = ["narrow", "standard", "wide"] as const;
export type ChatWidth = typeof CHAT_WIDTHS[number];
export const FONTS = ["geist", "system", "mono"] as const;
export type InterfaceFont = typeof FONTS[number];
export const TEXT_SIZES = ["small", "default", "large"] as const;
export type TextSize = typeof TEXT_SIZES[number];
/** The window's frame: the system title bar, or a thin top bar with the chat on a rounded surface. */
export const WINDOW_FRAMES = ["standard", "compact"] as const;
export type WindowFrame = typeof WINDOW_FRAMES[number];

export interface AppearancePrefs {
  theme: ThemeId;
  /** Tint the person's own messages in a bot's chat with that bot's color. */
  botColorBubbles: boolean;
  /** Show the folded list of a reply's tool steps. */
  showSteps: boolean;
  chatWidth: ChatWidth;
  font: InterfaceFont;
  textSize: TextSize;
  spellcheck: boolean;
  /** Takes effect on the window's next start on macOS, where the title bar is built with the window. */
  windowFrame: WindowFrame;
  /** The accelerator that brings Crew forward from any app, or null when it is off. */
  globalShortcut: string | null;
  /** Each download asks where to save it (the system's save dialog) instead of going to Downloads. */
  downloadAsk: boolean;
  /** A finished download opens in its default app instead of being shown in its folder. */
  downloadOpen: boolean;
}

/** Control+Option+C on macOS, Ctrl+Alt+C on Linux: Electron spells both the same. */
export const DEFAULT_GLOBAL_SHORTCUT = "Control+Alt+C";

export function defaultPrefs(): AppearancePrefs {
  return { theme: "default", botColorBubbles: false, showSteps: true, chatWidth: "standard", font: "geist", textSize: "default", spellcheck: true, windowFrame: "standard", globalShortcut: DEFAULT_GLOBAL_SHORTCUT, downloadAsk: false, downloadOpen: false };
}

const oneOf = <T extends string>(values: readonly T[], value: unknown, fallback: T): T => values.includes(value as T) ? value as T : fallback;
const flag = (value: unknown, fallback: boolean) => typeof value === "boolean" ? value : fallback;

/** Saved preferences with every unknown or broken field set back to its default. */
export function normalizedPrefs(value: unknown): AppearancePrefs {
  const base = defaultPrefs();
  if (!value || typeof value !== "object") return base;
  const saved = value as Record<string, unknown>;
  return {
    theme: oneOf(THEMES, saved.theme, base.theme),
    botColorBubbles: flag(saved.botColorBubbles, base.botColorBubbles),
    showSteps: flag(saved.showSteps, base.showSteps),
    chatWidth: oneOf(CHAT_WIDTHS, saved.chatWidth, base.chatWidth),
    font: oneOf(FONTS, saved.font, base.font),
    textSize: oneOf(TEXT_SIZES, saved.textSize, base.textSize),
    spellcheck: flag(saved.spellcheck, base.spellcheck),
    windowFrame: oneOf(WINDOW_FRAMES, saved.windowFrame, base.windowFrame),
    downloadAsk: flag(saved.downloadAsk, base.downloadAsk),
    downloadOpen: flag(saved.downloadOpen, base.downloadOpen),
    globalShortcut: saved.globalShortcut === null ? null : typeof saved.globalShortcut === "string" && saved.globalShortcut.length <= 64 ? saved.globalShortcut : base.globalShortcut,
  };
}

/**
 * Applies a change the window asked for. The global shortcut changes through its own call, which
 * checks and registers it, so it is not accepted here. Throws on a value outside the choices.
 */
export function applyPrefsChange(current: AppearancePrefs, change: unknown): AppearancePrefs {
  if (!change || typeof change !== "object" || Array.isArray(change)) throw new Error("appearance.error.invalid");
  const next = { ...current };
  for (const [key, value] of Object.entries(change as Record<string, unknown>)) {
    switch (key) {
      case "theme": next.theme = checked(THEMES, value); break;
      case "chatWidth": next.chatWidth = checked(CHAT_WIDTHS, value); break;
      case "font": next.font = checked(FONTS, value); break;
      case "textSize": next.textSize = checked(TEXT_SIZES, value); break;
      case "windowFrame": next.windowFrame = checked(WINDOW_FRAMES, value); break;
      case "botColorBubbles": case "showSteps": case "spellcheck": case "downloadAsk": case "downloadOpen":
        if (typeof value !== "boolean") throw new Error("appearance.error.invalid");
        next[key] = value; break;
      default: throw new Error("appearance.error.invalid");
    }
  }
  return next;
}
function checked<T extends string>(values: readonly T[], value: unknown): T {
  if (!values.includes(value as T)) throw new Error("appearance.error.invalid");
  return value as T;
}

/**
 * Whether the window must start again to show `wanted`: only on macOS, where the thin top bar is
 * the window's title bar style. Elsewhere the rounded chat surface changes at once and the system
 * frame stays.
 */
export function frameNeedsRestart(platform: NodeJS.Platform, wanted: WindowFrame, inUse: WindowFrame | null): boolean {
  return platform === "darwin" && inUse !== null && wanted !== inUse;
}
