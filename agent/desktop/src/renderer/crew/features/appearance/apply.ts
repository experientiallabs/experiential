import type { AppearanceStatus } from "../../../../main/crew-features/appearance/index.js";
import { normalizedPrefs, type AppearancePrefs } from "../../../../main/crew-features/appearance/prefs.js";
import { isThemeValue, THEME_TOKENS, type CustomTheme } from "../../../../main/crew-features/appearance/theme.js";

/** A copy of the last settings, so the next launch paints with them before the host answers. */
const CACHE = "crew.appearance.v1";

export interface AppearanceSnapshot { prefs: AppearancePrefs; theme: CustomTheme | null }

/** Puts the preferences on `<html>` as data attributes (appearance.css reads them) and a custom theme's tokens. */
export function applyAppearance({ prefs, theme }: AppearanceSnapshot, root: HTMLElement = document.documentElement): void {
  const custom = prefs.theme === "custom" && theme ? theme : null;
  root.dataset.crewTheme = custom ? "custom" : prefs.theme === "custom" ? "default" : prefs.theme;
  root.dataset.crewWidth = prefs.chatWidth;
  root.dataset.crewFont = prefs.font;
  root.dataset.crewText = prefs.textSize;
  if (prefs.botColorBubbles) root.dataset.crewBotBubbles = ""; else delete root.dataset.crewBotBubbles;
  if (prefs.showSteps) delete root.dataset.crewHideSteps; else root.dataset.crewHideSteps = "";
  for (const token of THEME_TOKENS) {
    // Checked again here: the cache lives in the page's storage.
    const value = custom?.tokens[token];
    if (value && isThemeValue(value)) root.style.setProperty(token, value); else root.style.removeProperty(token);
  }
}

export function cacheAppearance(status: AppearanceStatus): void {
  try { localStorage.setItem(CACHE, JSON.stringify({ prefs: status.prefs, theme: status.theme })); } catch { /* Storage is a convenience only. */ }
}

/** The cached preferences, or null on a first launch. */
export function cachedAppearance(): AppearanceSnapshot | null {
  try {
    const raw = localStorage.getItem(CACHE);
    if (!raw) return null;
    const saved = JSON.parse(raw) as { prefs?: unknown; theme?: CustomTheme | null };
    return { prefs: normalizedPrefs(saved.prefs), theme: saved.theme && typeof saved.theme === "object" ? saved.theme : null };
  } catch { return null; }
}
