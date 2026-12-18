import { app, clipboard, desktopCapturer, globalShortcut, nativeImage, powerSaveBlocker, screen, shell, systemPreferences } from "electron";
import { nativeHelper } from "../native/index.js";
import { LinuxComputerDriver } from "./linux-driver.js";
import { MacComputerDriver, openCommand, osascript } from "./mac-driver.js";
import { execProgram } from "./sandbox.js";
import { memoryPlatform, stubDriverFor, UnsupportedDriver, type ComputerPlatform } from "./platform.js";

/** The real platform: Electron's main-process APIs. The only computer module that imports Electron. */
export function electronPlatform(env: NodeJS.ProcessEnv): ComputerPlatform {
  const stub = stubDriverFor(env);
  // A stub screen never registers a real global shortcut or holds the display awake.
  if (stub) return memoryPlatform(stub);
  const driver = process.platform === "darwin" ? new MacComputerDriver({
    desktopCapturer, systemPreferences, screen, clipboard,
    openExternal: (url) => shell.openExternal(url),
  }, osascript, openCommand, nativeHelper()) : process.platform === "linux"
    ? new LinuxComputerDriver({ desktopCapturer, screen, openExternal: (url) => shell.openExternal(url) }, execProgram, env)
    : new UnsupportedDriver();
  let blocker: number | null = null;
  return {
    driver,
    registerShortcut: (accelerator, action) => globalShortcut.register(accelerator, action),
    unregisterShortcut: (accelerator) => globalShortcut.unregister(accelerator),
    keepAwake: (on) => {
      if (on && blocker === null) blocker = powerSaveBlocker.start("prevent-display-sleep");
      else if (!on && blocker !== null) { powerSaveBlocker.stop(blocker); blocker = null; }
    },
    openPath: async (path) => { const problem = await shell.openPath(path); if (problem) throw new Error("Could not open that folder."); },
    relaunch: () => { app.relaunch(); app.exit(0); },
    crop: async (frame, rect) => {
      const image = nativeImage.createFromBuffer(frame.data).crop({ x: Math.round(rect.x), y: Math.round(rect.y), width: Math.max(1, Math.round(rect.width)), height: Math.max(1, Math.round(rect.height)) });
      const size = image.getSize();
      return { data: image.toJPEG(85), mimeType: "image/jpeg", ...size, ...(frame.display ? { display: frame.display } : {}) };
    },
  };
}
