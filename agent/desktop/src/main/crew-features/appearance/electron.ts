import { app, clipboard, dialog, type BrowserWindow, globalShortcut, Menu, screen, shell, type MenuItemConstructorOptions } from "electron";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { crewMenuAccelerators, jumpAccelerator } from "../../../crew-shortcut-accelerators.js";
import { translate } from "../../../renderer/crew/locales/index.js";
import { runningShell } from "../shell/index.js";
import { contextMenuItems, downloadName, type ContextItem } from "./context-menu.js";
import { appearancePrefs, crewCommand } from "./index.js";
import { attachAppearancePlatform } from "./platform.js";
import { normalizedPrefs, type WindowFrame } from "./prefs.js";
import { clampBounds, parseWindowState, WINDOW_FILE, type WindowState } from "./window-state.js";

const text = (key: string, vars?: Record<string, string>) => translate(runningShell()?.locale ?? "en", key, vars);
/** Set by Save Image As: the next download of the window asks where to save. */
let saveNextAs = false;

/** `<user data>/crew/appearance/`, the feature's data folder. */
const folder = () => join(app.getPath("userData"), "crew", "appearance");

/**
 * The saved window bounds fitted to a display that exists now, for the Crew window's constructor;
 * empty when nothing was saved. Call after `ready`.
 */
export async function savedWindowBounds(): Promise<{ x?: number; y?: number; width?: number; height?: number }> {
  let saved: WindowState | null = null;
  try { saved = parseWindowState(JSON.parse(await readFile(join(folder(), WINDOW_FILE), "utf8"))); } catch { return {}; }
  if (!saved) return {};
  const area = screen.getDisplayMatching(saved).workArea;
  return clampBounds(saved, area);
}
/** The frame the Crew window was built with, once it is. */
let frameInUse: WindowFrame | null = null;

/**
 * The window frame saved in the appearance settings, as options for the Crew window's constructor.
 * On macOS "compact" hides the title bar behind a thin top bar with the window buttons inset; the
 * system frame stays elsewhere (the chat surface is still drawn rounded). Call after `ready`.
 */
export async function savedWindowFrame(): Promise<{ titleBarStyle?: "hiddenInset"; trafficLightPosition?: { x: number; y: number } }> {
  let saved: unknown = null;
  try { saved = JSON.parse(await readFile(join(folder(), "prefs.json"), "utf8")); } catch { saved = null; }
  frameInUse = normalizedPrefs(saved).windowFrame;
  return frameInUse === "compact" && process.platform === "darwin" ? { titleBarStyle: "hiddenInset", trafficLightPosition: { x: 12, y: 10 } } : {};
}

async function savedMaximized(): Promise<boolean> {
  try { return parseWindowState(JSON.parse(await readFile(join(folder(), WINDOW_FILE), "utf8")))?.maximized === true; } catch { return false; }
}

export interface CrewAppearanceWiring {
  /** The Crew window was made: bounds, context menu, spellcheck and downloads apply to it. */
  window(window: BrowserWindow): void;
  /** Crew's menus for the app menu: a "Crew" submenu and items for "View". */
  menu(): { crew: MenuItemConstructorOptions; view: MenuItemConstructorOptions[] };
}

/** Attaches Crew's appearance feature to Electron. Call in the Crew variant before the features start. */
export function attachCrewAppearance(options: { window: () => BrowserWindow | null; showWindow: () => void }): CrewAppearanceWiring {
  let registered: string | null = null;
  let spellcheck = true;
  const session = () => { const window = options.window(); return window && !window.isDestroyed() ? window.webContents.session : null; };
  attachAppearancePlatform({
    chooseThemeFile: async () => {
      const window = options.window();
      const settings = { title: text("appearance.theme.importTitle"), properties: ["openFile" as const], filters: [{ name: text("appearance.theme.fileType"), extensions: ["json"] }] };
      const result = window ? await dialog.showOpenDialog(window, settings) : await dialog.showOpenDialog(settings);
      return result.canceled ? null : result.filePaths[0] ?? null;
    },
    chooseThemeSavePath: async (name) => {
      const window = options.window();
      const settings = { title: text("appearance.theme.exportTitle"), defaultPath: `${name.replace(/[^\p{L}\p{N} _-]/gu, "").trim() || "theme"}.json`, filters: [{ name: text("appearance.theme.fileType"), extensions: ["json"] }] };
      const result = window ? await dialog.showSaveDialog(window, settings) : await dialog.showSaveDialog(settings);
      return result.canceled || !result.filePath ? null : result.filePath;
    },
    setSpellcheck: (on) => { spellcheck = on; session()?.setSpellCheckerEnabled(on); },
    setGlobalShortcut: (accelerator) => {
      if (accelerator === registered) return true;
      if (accelerator) {
        let ok = false;
        try { ok = globalShortcut.register(accelerator, options.showWindow); } catch { ok = false; }
        if (!ok) return false;
      }
      if (registered) globalShortcut.unregister(registered);
      registered = accelerator;
      return true;
    },
    frameInUse: () => frameInUse,
    restart: () => { app.relaunch(); app.quit(); },
  });
  app.on("will-quit", () => globalShortcut.unregisterAll());

  return {
    window: (window) => {
      window.webContents.session.setSpellCheckerEnabled(spellcheck);
      void savedMaximized().then((maximized) => {
        if (!maximized || window.isDestroyed()) return;
        // Maximizing a hidden window would show it; wait until it is shown.
        if (window.isVisible()) window.maximize(); else window.once("show", () => window.maximize());
      });
      let timer: NodeJS.Timeout | null = null;
      const save = () => {
        if (window.isDestroyed() || window.isMinimized() || window.isFullScreen()) return;
        const bounds = window.getNormalBounds();
        try {
          mkdirSync(folder(), { recursive: true, mode: 0o700 });
          writeFileSync(join(folder(), WINDOW_FILE), JSON.stringify({ ...bounds, maximized: window.isMaximized() }), { mode: 0o600 });
        } catch {
          // The next launch opens at the default size.
        }
      };
      const later = () => { if (timer) clearTimeout(timer); timer = setTimeout(save, 400); };
      window.on("resize", later); window.on("move", later); window.on("maximize", later); window.on("unmaximize", later);
      window.on("close", () => { if (timer) clearTimeout(timer); save(); });

      window.webContents.on("context-menu", (_event, params) => {
        const items = contextMenuItems({ ...params, dictionarySuggestions: params.dictionarySuggestions ?? [] }, process.platform, text);
        if (!items.length) return;
        const toMenu = (item: ContextItem): MenuItemConstructorOptions => {
          if (item.type === "separator") return { type: "separator" };
          const { action } = item;
          switch (action.kind) {
            case "role": return { label: item.label, role: action.role, enabled: item.enabled };
            case "replace": return { label: item.label, click: () => window.webContents.replaceMisspelling(action.word) };
            case "learn": return { label: item.label, click: () => window.webContents.session.addWordToSpellCheckerDictionary(action.word) };
            case "lookUp": return { label: item.label, enabled: item.enabled, click: () => window.webContents.showDefinitionForSelection() };
            case "openLink": return { label: item.label, click: () => void shell.openExternal(action.url) };
            case "copyLink": return { label: item.label, click: () => clipboard.writeText(action.url) };
            case "copyImage": return { label: item.label, click: () => window.webContents.copyImageAt(params.x, params.y) };
            // The picture goes through the window's download, so Save As asks where (and the download rules apply).
            case "saveImage": return { label: item.label, click: () => { saveNextAs = true; window.webContents.downloadURL(action.url); } };
          }
        };
        Menu.buildFromTemplate(items.map(toMenu)).popup({ window });
      });

      // Only this window's session can download; each file lands in Downloads under a free name.
      window.webContents.session.on("will-download", (_event, item, contents) => {
        if (contents !== window.webContents) { item.cancel(); return; }
        const downloads = app.getPath("downloads");
        const path = join(downloads, downloadName(item.getFilename(), (name) => existsSync(join(downloads, name))));
        const { downloadAsk, downloadOpen } = appearancePrefs();
        // Save Image As, or "Ask where to save": the system's save dialog picks the place (it starts at
        // the free name in Downloads). Otherwise the file goes straight to Downloads.
        if (saveNextAs || downloadAsk) {
          saveNextAs = false;
          const chosen = dialog.showSaveDialogSync(window, { title: text("shell2.download.saveTitle"), defaultPath: path, properties: ["createDirectory", "showOverwriteConfirmation"] });
          if (!chosen) { item.cancel(); return; }
          item.setSavePath(chosen);
        } else item.setSavePath(path);
        // Where it landed (the dialog may have moved it): opened in its app, or shown in its folder.
        item.once("done", (_done, state) => {
          if (state !== "completed") return;
          const saved = item.getSavePath() || path;
          if (downloadOpen) void shell.openPath(saved); else shell.showItemInFolder(saved);
        });
      });
    },
    // Accelerators come from the window's one shortcut registry and are shown, not registered: the
    // window's key listener runs the press once, and a click sends the same shortcut id.
    menu: () => {
      const shown = { registerAccelerator: false } as const;
      const item = (label: string, id: keyof typeof crewMenuAccelerators): MenuItemConstructorOptions =>
        ({ label, accelerator: crewMenuAccelerators[id], ...shown, click: () => crewCommand(id) });
      return {
        crew: { label: text("appearance.menu.crew"), submenu: [
          item(text("appearance.menu.newBot"), "new-bot"),
          item(text("appearance.menu.newChannel"), "new-channel"),
          { type: "separator" },
          item(text("appearance.menu.previousChat"), "previous-chat"),
          item(text("appearance.menu.nextChat"), "next-chat"),
          { label: text("appearance.menu.goTo"), submenu: Array.from({ length: 9 }, (_, index): MenuItemConstructorOptions => ({
            label: text("appearance.menu.chatNumber", { number: String(index + 1) }), accelerator: jumpAccelerator(index + 1), ...shown, click: () => crewCommand("jump", index + 1),
          })) },
          { type: "separator" },
          item(text("shortcuts.inbox"), "inbox"),
        ] },
        view: [
          item(text("appearance.menu.toggleSidebar"), "toggle-sidebar"),
          item(text("appearance.menu.find"), "find"),
          item(text("tour.shortcuts"), "shortcuts"),
          { type: "separator" },
        ],
      };
    },
  };
}
