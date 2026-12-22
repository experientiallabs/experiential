import type { SecretBox } from "./store.js";
import { osUsable } from "../../os-encryption.js";

/** The parts of Electron automations use. Absent in unit tests, where every call is a no-op. */
export interface AutomationSystem {
  box: SecretBox | null;
  /** Keeps the computer from sleeping while `on`. */
  keepAwake(on: boolean): void;
  /** GP-19: whether the computer runs on battery now. */
  onBattery(): boolean;
  /** GP-19: calls `listener` when the computer moves between battery and mains power. */
  onPower(listener: () => void): void;
  /** Calls `listener` when the computer wakes from sleep or the screen unlocks. */
  onWake(listener: () => void): void;
  /** A system notification, unless the app window has focus. Clicking it calls `opened`. */
  notify(title: string, body: string, opened: () => void): void;
  /** GP-58: calls `listener` when the app window gains (true) or loses (false) focus. */
  onFocus(listener: (focused: boolean) => void): void;
  /** Asks the user for files; empty when cancelled. */
  chooseFiles(title: string): Promise<string[]>;
}

const none: AutomationSystem = { box: null, keepAwake: () => {}, onBattery: () => false, onPower: () => {}, onWake: () => {}, onFocus: () => {}, notify: () => {}, chooseFiles: async () => [] };

/** Electron's power, notification and encryption APIs, loaded only inside the app. */
export async function loadSystem(): Promise<AutomationSystem> {
  let electron: typeof import("electron");
  try { electron = await import("electron"); } catch { return none; }
  // Outside Electron the package exports the binary's path, not the API.
  if (!electron || typeof electron !== "object" || !electron.powerSaveBlocker) return none;
  const { app, BrowserWindow, dialog, Notification, powerMonitor, powerSaveBlocker, safeStorage } = electron;
  let blocker: number | null = null;
  // Checked on each use, not at startup: the OS key store is touched only when a webhook needs it.
  const protectedStore = () => osUsable(safeStorage);
  const box: SecretBox = {
    seal: (value) => protectedStore() ? `os:${safeStorage.encryptString(value).toString("base64")}` : `plain:${value}`,
    open: (value) => value.startsWith("os:") ? safeStorage.decryptString(Buffer.from(value.slice(3), "base64")) : value.replace(/^plain:/, ""),
  };
  return {
    box,
    keepAwake(on) {
      if (on && blocker === null) blocker = powerSaveBlocker.start("prevent-app-suspension");
      else if (!on && blocker !== null) { powerSaveBlocker.stop(blocker); blocker = null; }
    },
    onBattery: () => powerMonitor.isOnBatteryPower(),
    onPower(listener) {
      powerMonitor.on("on-battery", listener);
      powerMonitor.on("on-ac", listener);
    },
    onWake(listener) {
      powerMonitor.on("resume", listener);
      powerMonitor.on("unlock-screen", listener);
    },
    onFocus(listener) {
      const watch = (window: InstanceType<typeof BrowserWindow>) => { window.on("focus", () => listener(true)); window.on("blur", () => listener(false)); };
      for (const window of BrowserWindow.getAllWindows()) watch(window);
      app.on("browser-window-created", (_event, window) => watch(window));
    },
    async chooseFiles(title) {
      const window = BrowserWindow.getFocusedWindow() ?? BrowserWindow.getAllWindows()[0];
      const options = { title, properties: ["openFile", "multiSelections"] as ("openFile" | "multiSelections")[] };
      const result = window ? await dialog.showOpenDialog(window, options) : await dialog.showOpenDialog(options);
      return result.canceled ? [] : result.filePaths;
    },
    notify(title, body, opened) {
      if (!Notification.isSupported() || BrowserWindow.getFocusedWindow()) return;
      const notice = new Notification({ title: title.slice(0, 120), body: body.replace(/\s+/g, " ").slice(0, 240), silent: false });
      notice.on("click", () => {
        const window = BrowserWindow.getAllWindows()[0];
        if (window) { if (window.isMinimized()) window.restore(); window.show(); window.focus(); }
        app.focus({ steal: true });
        opened();
      });
      notice.show();
    },
  };
}
