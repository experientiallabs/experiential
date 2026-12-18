import { app, BrowserWindow, clipboard, desktopCapturer, globalShortcut, Menu, nativeImage, powerSaveBlocker, screen, shell, systemPreferences, Tray } from "electron";
import { join } from "node:path";
import { nativeHelper } from "../native/index.js";
import { LinuxComputerDriver } from "./linux-driver.js";
import { MacComputerDriver, openCommand, osascript } from "./mac-driver.js";
import { execProgram } from "./sandbox.js";
import { memoryPlatform, stubDriverFor, UnsupportedDriver, type ComputerPlatform } from "./platform.js";

const ASK_PAGE = (title: string, placeholder: string, note: string) => `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>
:root{color-scheme:light dark;--ink:light-dark(#0a0a0a,#f2f2f2);--muted:light-dark(#6b6e6b,#b3b3b3);--surface:light-dark(#fff,#1a1a1a);--line:light-dark(#e0e0e0,rgb(255 255 255/.24));--accent:light-dark(#168a49,#b6f7c8)}
html,body{margin:0;height:100%;background:transparent;font:13px -apple-system,system-ui,sans-serif;color:var(--ink)}
form{box-sizing:border-box;height:100%;display:flex;flex-direction:column;gap:8px;padding:12px;border:1px solid var(--line);border-radius:10px;background:var(--surface)}
header{display:flex;gap:8px;align-items:baseline}strong{font-weight:600;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}small{color:var(--muted)}
input{box-sizing:border-box;width:100%;border:1px solid var(--line);border-radius:6px;padding:6px 10px;font:inherit;color:inherit;background:transparent;outline:none}input:focus{border-color:var(--accent)}
</style><form><header><strong></strong><small></small></header><input autofocus></form>
<script>const [t,p,n]=${JSON.stringify([title, placeholder, note])};document.querySelector("strong").textContent=t;document.querySelector("small").textContent=n;const i=document.querySelector("input");i.placeholder=p;if(!p)i.hidden=true;
document.querySelector("form").onsubmit=(e)=>{e.preventDefault();document.title="ask:"+encodeURIComponent(i.value)};addEventListener("keydown",(e)=>{if(e.key==="Escape")document.title="cancel"});</script>`;

/**
 * A question box beside the pointer, over every app. The page has no preload or Node: it answers by
 * setting its title, which the main process reads. Dismissed on Escape, on losing focus, or after
 * a minute.
 */
function askNearPointer({ at, title, placeholder, note }: { at: { x: number; y: number }; title: string; placeholder: string; note?: string }): Promise<string | null> {
  return new Promise((resolve) => {
    const area = screen.getDisplayNearestPoint({ x: Math.round(at.x), y: Math.round(at.y) }).workArea;
    const width = 360, height = placeholder ? 96 : 64;
    const x = Math.min(Math.max(area.x, Math.round(at.x + 16)), area.x + area.width - width);
    const y = Math.min(Math.max(area.y, Math.round(at.y + 16)), area.y + area.height - height);
    const window = new BrowserWindow({ x, y, width, height, frame: false, transparent: true, resizable: false, alwaysOnTop: true, skipTaskbar: true, show: false, hasShadow: true,
      webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false } });
    window.setAlwaysOnTop(true, "pop-up-menu");
    window.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
    let done = false;
    const finish = (answer: string | null) => { if (done) return; done = true; clearTimeout(timer); resolve(answer); if (!window.isDestroyed()) window.close(); };
    const timer = setTimeout(() => finish(null), placeholder ? 60_000 : 4000);
    window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
    window.webContents.on("will-navigate", (event) => event.preventDefault());
    window.on("page-title-updated", (event, value) => {
      event.preventDefault();
      if (value === "cancel") finish(null);
      else if (value.startsWith("ask:")) finish(decodeURIComponent(value.slice(4)).slice(0, 4000));
    });
    window.on("blur", () => finish(null));
    window.on("closed", () => finish(null));
    void window.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(ASK_PAGE(title, placeholder, note ?? ""))}`).then(() => { if (!done) { window.show(); window.focus(); } });
  });
}

/** The real platform: Electron's main-process APIs. The only computer module that imports Electron. */
export function electronPlatform(env: NodeJS.ProcessEnv): ComputerPlatform {
  const stub = stubDriverFor(env);
  // A stub screen never registers a real global shortcut or holds the display awake.
  if (stub) return memoryPlatform(stub);
  const helper = process.platform === "darwin" ? nativeHelper() : null;
  const driver = process.platform === "darwin" ? new MacComputerDriver({
    desktopCapturer, systemPreferences, screen, clipboard,
    openExternal: (url) => shell.openExternal(url),
  }, osascript, openCommand, helper) : process.platform === "linux"
    ? new LinuxComputerDriver({ desktopCapturer, screen, openExternal: (url) => shell.openExternal(url) }, execProgram, env)
    : new UnsupportedDriver();
  let blocker: number | null = null;
  let tray: Tray | null = null;
  let pointer: BrowserWindow | null = null;
  let pointerTimer: ReturnType<typeof setTimeout> | null = null;
  return {
    driver, helper,
    askNearPointer: (options) => askNearPointer(options),
    registerShortcut: (accelerator, action) => globalShortcut.register(accelerator, action),
    unregisterShortcut: (accelerator) => globalShortcut.unregister(accelerator),
    keepAwake: (on) => {
      if (on && blocker === null) blocker = powerSaveBlocker.start("prevent-display-sleep");
      else if (!on && blocker !== null) { powerSaveBlocker.stop(blocker); blocker = null; }
    },
    openExternal: (url) => shell.openExternal(url),
    openPath: async (path) => { const problem = await shell.openPath(path); if (problem) throw new Error("Could not open that folder."); },
    relaunch: () => { app.relaunch(); app.exit(0); },
    indicator: (menu) => {
      if (!menu) { tray?.destroy(); tray = null; return; }
      if (!tray) {
        // macOS shows the title as text in the menu bar; Linux trays need a picture.
        const icon = process.platform === "darwin" ? nativeImage.createEmpty() : nativeImage.createFromPath(join(__dirname, "branding", "experiential.png")).resize({ width: 16, height: 16 });
        tray = new Tray(icon);
      }
      if (process.platform === "darwin") tray.setTitle(menu.title);
      tray.setToolTip(menu.title);
      tray.setContextMenu(Menu.buildFromTemplate(menu.items.map((item) => ({ label: item.label, enabled: item.enabled !== false && item.action !== undefined, click: item.action }))));
    },
    showPointer: (at, label) => {
      // A click-through mark that never takes focus: a dot and the bot's name, gone after a moment.
      if (!pointer || pointer.isDestroyed()) {
        pointer = new BrowserWindow({ width: 160, height: 28, frame: false, transparent: true, resizable: false, movable: false, focusable: false, skipTaskbar: true, hasShadow: false, show: false, alwaysOnTop: true,
          webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, javascript: false } });
        pointer.setIgnoreMouseEvents(true);
        pointer.setAlwaysOnTop(true, "screen-saver");
        pointer.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
      }
      const name = label.replace(/[<>&"]/g, "").slice(0, 24);
      void pointer.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(`<!doctype html><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><style>html,body{margin:0;background:transparent;font:600 11px -apple-system,system-ui,sans-serif}div{display:flex;align-items:center;gap:6px}i{width:12px;height:12px;border-radius:50%;background:#168a49;box-shadow:0 0 0 3px #fff}span{padding:2px 6px;border-radius:6px;background:#0a0a0a;color:#fff}</style><div><i></i><span>${name}</span></div>`)}`);
      pointer.setPosition(Math.round(at.x - 6), Math.round(at.y - 14));
      pointer.showInactive();
      if (pointerTimer) clearTimeout(pointerTimer);
      pointerTimer = setTimeout(() => pointer?.hide(), 1500);
    },
    crop: async (frame, rect) => {
      const image = nativeImage.createFromBuffer(frame.data).crop({ x: Math.round(rect.x), y: Math.round(rect.y), width: Math.max(1, Math.round(rect.width)), height: Math.max(1, Math.round(rect.height)) });
      const size = image.getSize();
      return { data: image.toJPEG(85), mimeType: "image/jpeg", ...size, ...(frame.display ? { display: frame.display } : {}) };
    },
  };
}
