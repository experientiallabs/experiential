/** The operating-system parts the built-in browser needs. Injected so the feature runs in tests without Electron. */
export interface BrowserPlatform {
  /** The system language, such as en-US. */
  locale(): string;
  /** The system file picker; the files the user picks, or none. */
  openFiles(multiple: boolean): Promise<string[]>;
  /** The system save panel; the chosen path, or null. */
  saveFile(defaultName: string): Promise<string | null>;
  openPath(path: string): Promise<void>;
}

/** Electron's platform. The only browser module that imports Electron, lazily, in the main process. */
export async function electronBrowserPlatform(): Promise<BrowserPlatform> {
  const { app, BrowserWindow, dialog, shell } = await import("electron");
  const parent = () => BrowserWindow.getFocusedWindow() ?? BrowserWindow.getAllWindows()[0];
  return {
    locale: () => app.getLocale() || "en-US",
    async openFiles(multiple) {
      const window = parent();
      const options = { title: "Choose files for the page", properties: multiple ? ["openFile" as const, "multiSelections" as const] : ["openFile" as const] };
      const result = window ? await dialog.showOpenDialog(window, options) : await dialog.showOpenDialog(options);
      return result.canceled ? [] : result.filePaths;
    },
    async saveFile(defaultName) {
      const window = parent();
      const options = { title: "Export browser steps", defaultPath: defaultName, filters: [{ name: "Archive", extensions: ["tar"] }] };
      const result = window ? await dialog.showSaveDialog(window, options) : await dialog.showSaveDialog(options);
      return result.canceled || !result.filePath ? null : result.filePath;
    },
    async openPath(path) { const problem = await shell.openPath(path); if (problem) throw new Error("Could not open that folder."); },
  };
}

/** A platform for tests: answers from fixed values. */
export function memoryBrowserPlatform(files: string[] = [], save: string | null = null): BrowserPlatform & { opened: string[] } {
  const opened: string[] = [];
  return { opened, locale: () => "en-US", openFiles: async () => files, saveFile: async () => save, openPath: async (path) => { opened.push(path); } };
}
