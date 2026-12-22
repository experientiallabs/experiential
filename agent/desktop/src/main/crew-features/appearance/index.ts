import { readFile, stat } from "node:fs/promises";
import type { CrewMenuShortcut } from "../../../crew-shortcut-accelerators.js";
import { translate } from "../../../renderer/crew/locales/index.js";
import { runningShell } from "../shell/index.js";
import { defineCrewFeature, type CrewFeatureContext } from "../types.js";
import { checkAccelerator } from "./accelerator.js";
import { appearancePlatform } from "./platform.js";
import { applyPrefsChange, frameNeedsRestart, normalizedPrefs, type AppearancePrefs, type WindowFrame } from "./prefs.js";
import { parseTheme, sanitizeTheme, ThemeError, type CustomTheme } from "./theme.js";

export type { AppearancePrefs, CustomTheme, WindowFrame };

export interface AppearanceStatus {
  prefs: AppearancePrefs;
  /** The imported theme, used when `prefs.theme` is "custom". */
  theme: CustomTheme | null;
  /** Why the global shortcut is not working, as shown text; null when it is (or it is off). */
  shortcutProblem: string | null;
  platform: NodeJS.Platform;
  /** The frame the window was built with (null when unknown). */
  frameInUse: WindowFrame | null;
  /** The chosen frame needs a restart to show ("Restart now"). */
  frameNeedsRestart: boolean;
}

/** What Crew's appearance settings call in the host. */
export interface AppearanceApi {
  status(): Promise<AppearanceStatus>;
  change(change: Partial<Omit<AppearancePrefs, "globalShortcut">>): Promise<AppearanceStatus>;
  importTheme(): Promise<AppearanceStatus | null>;
  removeTheme(): Promise<AppearanceStatus>;
  /** Checks, registers and saves a global shortcut; null turns it off. Throws when it cannot be used. */
  setGlobalShortcut(accelerator: string | null): Promise<AppearanceStatus>;
  /** Starts the app again, so a new window frame shows. */
  restart(): Promise<void>;
}

/** Commands the app menu sends to the window: ids of the window's shortcut registry. */
export type CrewCommand = CrewMenuShortcut;

const PREFS = "prefs.json";
const THEME = "theme.json";
const MAX_THEME_FILE = 16_384;

let context: CrewFeatureContext | null = null;
let prefs: AppearancePrefs = normalizedPrefs(undefined);
let theme: CustomTheme | null = null;
let shortcutProblem: string | null = null;
let writing: Promise<unknown> = Promise.resolve();

const locale = () => runningShell()?.locale ?? "en";
const text = (key: string, vars?: Record<string, string>) => translate(locale(), key, vars);

/** Sends a menu command to the window (`index`: the bot number for `jump`). Ignored before Crew's features start. */
export function crewCommand(name: CrewCommand, index?: number): void {
  context?.emit("command", { name, index });
}

/** Host failures in the window's language. */
function localized(error: unknown): Error {
  if (error instanceof ThemeError) return new Error(text(error.key, error.vars));
  const message = (error as Error).message;
  return new Error(message.startsWith("appearance.") ? text(message) : message);
}
async function guarded<T>(action: () => Promise<T>): Promise<T> {
  try { return await action(); } catch (error) { throw localized(error); }
}
function status(): AppearanceStatus {
  const frameInUse = appearancePlatform()?.frameInUse() ?? null;
  return { prefs, theme, shortcutProblem, platform: process.platform, frameInUse, frameNeedsRestart: frameNeedsRestart(process.platform, prefs.windowFrame, frameInUse) };
}
async function save(ctx: CrewFeatureContext, next: AppearancePrefs): Promise<void> {
  const write = writing.then(() => ctx.writeJson(PREFS, next));
  writing = write.catch(() => {});
  await write;
  prefs = next;
}
/** Registers the saved shortcut; a refusal is remembered and shown in settings, never thrown. */
function registerShortcut(): void {
  const platform = appearancePlatform();
  if (!platform) return;
  const accelerator = prefs.globalShortcut;
  const ok = platform.setGlobalShortcut(accelerator);
  shortcutProblem = ok || !accelerator ? null : text("appearance.shortcut.taken", { shortcut: accelerator });
}

/** The preferences now, for a bot's app_settings tool. */
export function appearancePrefs(): AppearancePrefs { return prefs; }
/**
 * A change from outside the window (a bot's app_settings, after the person allowed it): saved like
 * the window's own, and sent to the window, which applies it at once.
 */
export async function changeAppearance(change: Partial<Omit<AppearancePrefs, "globalShortcut">>): Promise<AppearancePrefs> {
  const ctx = context;
  if (!ctx) throw new Error("Crew's appearance is not available yet.");
  await guarded(async () => {
    const next = applyPrefsChange(prefs, change);
    if (next.theme === "custom" && !theme) throw new Error("appearance.error.noTheme");
    await save(ctx, next);
  });
  ctx.emit("changed", status());
  return prefs;
}

export const appearanceFeature = defineCrewFeature<AppearanceApi>({
  id: "appearance",
  title: "Crew",
  onReady: async (ctx) => {
    context = ctx;
    prefs = normalizedPrefs(await ctx.readJson<unknown>(PREFS, null));
    try { theme = sanitizeTheme(await ctx.readJson<unknown>(THEME, null)); } catch { theme = null; }
    appearancePlatform()?.setSpellcheck(prefs.spellcheck);
    registerShortcut();
  },
  handlers: {
    status: () => status(),
    change: (ctx, change) => guarded(async () => {
      const next = applyPrefsChange(prefs, change);
      if (next.theme === "custom" && !theme) throw new Error("appearance.error.noTheme");
      const spellcheckChanged = next.spellcheck !== prefs.spellcheck;
      await save(ctx, next);
      if (spellcheckChanged) appearancePlatform()?.setSpellcheck(next.spellcheck);
      return status();
    }),
    restart: () => guarded(async () => {
      const platform = appearancePlatform();
      if (!platform) throw new Error("appearance.frame.unavailable");
      platform.restart();
    }),
    importTheme: (ctx) => guarded(async () => {
      const platform = appearancePlatform();
      if (!platform) throw new Error("appearance.error.unavailable");
      const path = await platform.chooseThemeFile();
      if (!path) return null;
      if ((await stat(path)).size > MAX_THEME_FILE) throw new ThemeError("appearance.error.themeTooLarge");
      const imported = parseTheme(await readFile(path, "utf8"));
      await ctx.writeJson(THEME, imported);
      theme = imported;
      await save(ctx, { ...prefs, theme: "custom" });
      return status();
    }),
    removeTheme: (ctx) => guarded(async () => {
      await ctx.writeJson(THEME, null);
      theme = null;
      await save(ctx, { ...prefs, theme: prefs.theme === "custom" ? "default" : prefs.theme });
      return status();
    }),
    setGlobalShortcut: (ctx, value) => guarded(async () => {
      if (value !== null && typeof value !== "string") throw new Error("appearance.error.invalid");
      const platform = appearancePlatform();
      if (value === null) {
        platform?.setGlobalShortcut(null);
        shortcutProblem = null;
        await save(ctx, { ...prefs, globalShortcut: null });
        return status();
      }
      const result = checkAccelerator(value);
      if ("problem" in result) throw new Error(result.problem);
      if (platform && !platform.setGlobalShortcut(result.accelerator)) {
        // The previous shortcut stays registered; the new one belongs to another app.
        throw new Error(text("appearance.shortcut.taken", { shortcut: result.accelerator }));
      }
      shortcutProblem = null;
      await save(ctx, { ...prefs, globalShortcut: result.accelerator });
      return status();
    }),
  },
});
