import { join } from "node:path";
import type { PaneElectron, PaneView } from "./pane.js";
import { PIP_CHANNEL, type PipElectron } from "./pip.js";

/** The operating-system parts the built-in browser needs. Injected so the feature runs in tests without Electron. */
export interface BrowserPlatform {
  /** The system language, such as en-US. */
  locale(): string;
  /** The system file picker; the files the user picks, or none. */
  openFiles(multiple: boolean): Promise<string[]>;
  /** The system folder picker; the folder the user picks, or null. */
  openFolder(title: string): Promise<string | null>;
  /** The system save panel; the chosen path, or null. */
  saveFile(defaultName: string): Promise<string | null>;
  openPath(path: string): Promise<void>;
  /** Puts a PNG or JPEG on the clipboard; false when the picture could not be read. */
  copyImage(data: Buffer): Promise<boolean>;
  /** The floating window's Electron pieces; null where there is no window system (tests). */
  pip: (() => Promise<PipElectron>) | null;
  /** The native page's Electron pieces; null where there is no app window (tests). */
  pane: (() => Promise<PaneElectron>) | null;
}

/** Electron's platform. The only browser module that imports Electron, lazily, in the main process. */
export async function electronBrowserPlatform(): Promise<BrowserPlatform> {
  const { app, BrowserWindow, clipboard, ClipboardItem, dialog, ipcMain, nativeImage, session, shell, WebContentsView } = await import("electron");
  const parent = () => BrowserWindow.getFocusedWindow() ?? BrowserWindow.getAllWindows()[0];
  // The app's own window: the one showing the app's page (not a floating or viewer window).
  const appWindow = () => BrowserWindow.getAllWindows().find((window) => !window.isDestroyed() && window.webContents.getURL().startsWith("exp-code://app/")) ?? null;
  const pip: PipElectron = {
    BrowserWindow: BrowserWindow as unknown as PipElectron["BrowserWindow"],
    session: session as unknown as PipElectron["session"],
    listen: (listener) => { ipcMain.on(PIP_CHANNEL, (event, message: unknown) => listener(event.sender.id, message)); },
    preload: join(__dirname, "browser-pip-preload.cjs"),
  };
  const pane: PaneElectron = {
    WebContentsView: WebContentsView as unknown as PaneElectron["WebContentsView"],
    session: session as unknown as PaneElectron["session"],
    host: () => {
      const window = appWindow();
      return window ? {
        addChildView: (view: PaneView) => window.contentView.addChildView(view as unknown as InstanceType<typeof WebContentsView>),
        removeChildView: (view: PaneView) => window.contentView.removeChildView(view as unknown as InstanceType<typeof WebContentsView>),
      } : null;
    },
  };
  return {
    locale: () => app.getLocale() || "en-US",
    async openFiles(multiple) {
      const window = parent();
      const options = { title: "Choose files for the page", properties: multiple ? ["openFile" as const, "multiSelections" as const] : ["openFile" as const] };
      const result = window ? await dialog.showOpenDialog(window, options) : await dialog.showOpenDialog(options);
      return result.canceled ? [] : result.filePaths;
    },
    async openFolder(title) {
      const window = parent();
      const options = { title, properties: ["openDirectory" as const, "showHiddenFiles" as const] };
      const result = window ? await dialog.showOpenDialog(window, options) : await dialog.showOpenDialog(options);
      return result.canceled ? null : result.filePaths[0] ?? null;
    },
    async saveFile(defaultName) {
      const window = parent();
      const options = { title: "Export browser steps", defaultPath: defaultName, filters: [{ name: "Archive", extensions: ["tar"] }] };
      const result = window ? await dialog.showSaveDialog(window, options) : await dialog.showSaveDialog(options);
      return result.canceled || !result.filePath ? null : result.filePath;
    },
    async openPath(path) { const problem = await shell.openPath(path); if (problem) throw new Error("Could not open that folder."); },
    async copyImage(data) {
      const image = nativeImage.createFromBuffer(data);
      if (image.isEmpty()) return false;
      await clipboard.write([new ClipboardItem({ "image/png": new Blob([new Uint8Array(image.toPNG())], { type: "image/png" }) })]);
      return true;
    },
    pip: async () => pip,
    pane: async () => pane,
  };
}

/** A platform for tests: answers from fixed values. */
export function memoryBrowserPlatform(files: string[] = [], save: string | null = null, folder: string | null = null): BrowserPlatform & { opened: string[]; copied: Buffer[] } {
  const opened: string[] = [];
  const copied: Buffer[] = [];
  return {
    opened, copied, locale: () => "en-US", openFiles: async () => files, openFolder: async () => folder, saveFile: async () => save,
    openPath: async (path) => { opened.push(path); },
    copyImage: async (data) => { copied.push(data); return true; },
    pip: null, pane: null,
  };
}
