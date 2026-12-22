import type { UpdatesPlatform } from "./platform.js";

/**
 * Builds the Electron side of the updater. Electron is imported lazily so the feature module (and its
 * unit tests) load without it; outside Electron this resolves to null.
 */
export async function electronUpdatesPlatform(): Promise<UpdatesPlatform | null> {
  let electron: typeof import("electron");
  try { electron = await import("electron"); } catch { return null; }
  const { app, BrowserWindow, powerMonitor, powerSaveBlocker, shell } = electron;
  let blocker: number | null = null;
  if (!app || typeof app.getVersion !== "function") return null;
  let away: number | null = null;
  const watched = new WeakSet<object>();
  const track = () => {
    for (const window of BrowserWindow.getAllWindows()) {
      if (watched.has(window)) continue;
      watched.add(window);
      const leave = () => { away ??= Date.now(); };
      const back = () => { if (window.isVisible() && !window.isMinimized() && window.isFocused()) away = null; };
      window.on("blur", leave); window.on("hide", leave); window.on("minimize", leave);
      window.on("focus", back); window.on("show", back); window.on("restore", back);
    }
  };
  app.on("browser-window-created", () => setTimeout(track, 0));
  track();
  return {
    version: () => app.getVersion(),
    platform: process.platform,
    arch: process.arch,
    appImage: process.platform === "linux" && process.env.APPIMAGE ? process.env.APPIMAGE : null,
    idleSeconds: () => powerMonitor.getSystemIdleTime(),
    awaySince: () => {
      track();
      const windows = BrowserWindow.getAllWindows().filter((window) => !window.isDestroyed());
      if (!windows.length) return away ?? Date.now();
      const present = windows.some((window) => window.isVisible() && !window.isMinimized() && window.isFocused());
      if (present) { away = null; return null; }
      return away ??= Date.now();
    },
    onResume: (listener) => { powerMonitor.on("resume", listener); },
    holdAwake: (on) => {
      if (on && blocker === null) blocker = powerSaveBlocker.start("prevent-app-suspension");
      if (!on && blocker !== null) { powerSaveBlocker.stop(blocker); blocker = null; }
    },
    openPath: async (path) => { const problem = await shell.openPath(path); if (problem) throw new Error(problem); },
    relaunch: (executable) => { app.relaunch({ execPath: executable, args: process.argv.slice(1) }); app.exit(0); },
  };
}
