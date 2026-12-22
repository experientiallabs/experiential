import { app, BrowserWindow, clipboard, desktopCapturer, globalShortcut, Menu, nativeImage, powerSaveBlocker, screen, shell, systemPreferences, Tray } from "electron";
import { join } from "node:path";
import { nativeHelper } from "../native/index.js";
import { recordScreen } from "./electron-recorder.js";
import { LinuxComputerDriver } from "./linux-driver.js";
import { MacComputerDriver, openCommand, osascript } from "./mac-driver.js";
import { execProgram } from "./sandbox.js";
import { memoryPlatform, stubDriverFor, UnsupportedDriver, type ComputerPlatform, type PointerBox } from "./platform.js";

const BOX_PAGE = (title: string, placeholder: string, note: string) => `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>
:root{color-scheme:light dark;--ink:light-dark(#0a0a0a,#f2f2f2);--muted:light-dark(#6b6e6b,#b3b3b3);--surface:light-dark(#fff,#1a1a1a);--line:light-dark(#e0e0e0,rgb(255 255 255/.24));--accent:light-dark(#148245,#4cc47a);--hover:light-dark(#efefef,rgb(255 255 255/.07))}
html,body{margin:0;height:100%;background:transparent;font:13px -apple-system,system-ui,sans-serif;color:var(--ink)}
main{box-sizing:border-box;height:100%;display:flex;flex-direction:column;gap:8px;padding:12px;border:1px solid var(--line);border-radius:10px;background:var(--surface)}
header{display:flex;gap:8px;align-items:baseline}strong{font-weight:600;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}small{color:var(--muted)}
input{box-sizing:border-box;width:100%;border:1px solid var(--line);border-radius:6px;padding:6px 10px;font:inherit;color:inherit;background:transparent;outline:none}input:focus{border-color:var(--accent)}
#reply{flex:1;overflow:auto;white-space:pre-wrap;line-height:1.5}#reply:empty{display:none}
nav{display:flex;gap:6px;justify-content:flex-end}nav:empty{display:none}button{border:1px solid var(--line);border-radius:6px;background:transparent;color:inherit;padding:4px 10px;font:inherit;font-size:12px}button:hover{background:var(--hover)}
</style><main><header><strong></strong><small id="note"></small></header><form><input autofocus></form><div id="reply"></div><nav></nav></main>
<script>const [t,p,n]=${JSON.stringify([title, placeholder, note])};const $=(s)=>document.querySelector(s);$("strong").textContent=t;$("#note").textContent=n;const i=$("input");i.placeholder=p;if(!p)$("form").hidden=true;
$("form").onsubmit=(e)=>{e.preventDefault();if(!i.value.trim())return;document.title="ask:"+encodeURIComponent(i.value)};addEventListener("keydown",(e)=>{if(e.key==="Escape")document.title="close:"+Date.now()});
window.show=(s)=>{$("form").hidden=true;if(s.status!==undefined)$("#note").textContent=s.status;if(s.text!==undefined)$("#reply").textContent=s.text;const nav=$("nav");nav.textContent="";for(const [label,action] of s.actions||[]){const b=document.createElement("button");b.textContent=label;b.onclick=()=>{document.title=action+":"+Date.now()};nav.append(b)}};</script>`;

/**
 * A box beside the pointer, over every app: asks a question, then shows the reply as it streams. The
 * page has no preload or Node: it answers by setting its title, which the main process reads, and the
 * main process updates it by calling its one show() function. Closed on Escape or after its timeout.
 */
function pointerBox({ at, title, placeholder, note }: { at: { x: number; y: number }; title: string; placeholder: string; note?: string }): PointerBox {
  const area = screen.getDisplayNearestPoint({ x: Math.round(at.x), y: Math.round(at.y) }).workArea;
  const width = 380, height = placeholder ? 96 : 64;
  const x = Math.min(Math.max(area.x, Math.round(at.x + 16)), area.x + area.width - width);
  const y = Math.min(Math.max(area.y, Math.round(at.y + 16)), area.y + area.height - 260);
  const window = new BrowserWindow({ x, y, width, height, frame: false, transparent: true, resizable: false, alwaysOnTop: true, skipTaskbar: true, show: false, hasShadow: true,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false } });
  window.setAlwaysOnTop(true, "pop-up-menu");
  window.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  let answered = false;
  let resolve!: (value: string | null) => void;
  const answer = new Promise<string | null>((done) => { resolve = done; });
  const actions = new Set<(action: string) => void>();
  let timer = setTimeout(() => close(), placeholder ? 60_000 : 4000);
  const close = () => { clearTimeout(timer); if (!answered) { answered = true; resolve(null); } if (!window.isDestroyed()) window.close(); };
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.on("will-navigate", (event) => event.preventDefault());
  window.on("page-title-updated", (event, value) => {
    event.preventDefault();
    const [kind, rest] = [value.slice(0, value.indexOf(":")), value.slice(value.indexOf(":") + 1)];
    if (kind === "ask" && !answered) { answered = true; resolve(decodeURIComponent(rest).slice(0, 4000)); }
    else if (kind === "close") close();
    else for (const listener of actions) listener(kind);
  });
  window.on("blur", () => { if (!answered) close(); });
  window.on("closed", () => { clearTimeout(timer); if (!answered) { answered = true; resolve(null); } });
  void window.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(BOX_PAGE(title, placeholder, note ?? ""))}`).then(() => { if (!window.isDestroyed()) { window.show(); window.focus(); } });
  return {
    answer,
    update(state) {
      if (window.isDestroyed()) return;
      clearTimeout(timer);
      // A reply box closes itself a while after the reply ends.
      timer = setTimeout(() => close(), state.done ? 30_000 : 10 * 60_000);
      if (window.getSize()[1]! < 220) window.setSize(width, 220);
      void window.webContents.executeJavaScript(`window.show(${JSON.stringify({ ...state, actions: state.actions ?? [] })})`).catch(() => {});
    },
    onAction(listener) { actions.add(listener); },
    close,
  };
}

const PILL_PAGE = `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Recording</title><style>
:root{color-scheme:light dark;--ink:light-dark(#0a0a0a,#f2f2f2);--muted:light-dark(#6b6e6b,#b3b3b3);--surface:light-dark(#fff,#1a1a1a);--line:light-dark(#e0e0e0,rgb(255 255 255/.24));--danger:light-dark(#c0362c,#f0675c);--hover:light-dark(#efefef,rgb(255 255 255/.07))}
html,body{margin:0;height:100%;background:transparent;font:13px -apple-system,system-ui,sans-serif;color:var(--ink);overflow:hidden}
main{box-sizing:border-box;height:100%;display:flex;align-items:center;gap:8px;padding:0 6px 0 12px;border:1px solid var(--line);border-radius:10px;background:var(--surface);-webkit-app-region:drag}
i{width:8px;height:8px;border-radius:50%;background:var(--danger)}span{flex:1;font-variant-numeric:tabular-nums}
button{-webkit-app-region:no-drag;border:1px solid var(--line);border-radius:6px;background:transparent;color:inherit;height:24px;padding:0 10px;font:inherit;font-size:12px}button:hover{background:var(--hover)}
</style><main><i></i><span id="time" role="status">Recording 0:00</span><button id="stop" type="button">Stop</button></main>
<script>let since=Date.now();window.start=(at)=>{since=at};const tick=()=>{const s=Math.max(0,Math.floor((Date.now()-since)/1000));document.getElementById("time").textContent="Recording "+Math.floor(s/60)+":"+String(s%60).padStart(2,"0")};setInterval(tick,500);tick();
document.getElementById("stop").onclick=()=>{document.title="stop:"+Date.now()};</script>`;
let pill: BrowserWindow | null = null;
/**
 * The pill while the screen is recorded: a small window at the top of the screen over every app, with
 * the time and Stop. No Node or preload: Stop sets the page title, which the main process reads.
 */
function recordingPill(since: number | null, stop: () => void): void {
  if (since === null) { if (pill && !pill.isDestroyed()) pill.close(); pill = null; return; }
  if (pill && !pill.isDestroyed()) { void pill.webContents.executeJavaScript(`window.start(${since})`).catch(() => {}); return; }
  const area = screen.getDisplayNearestPoint(screen.getCursorScreenPoint()).workArea;
  const window = new BrowserWindow({ title: "Recording", width: 200, height: 40, x: Math.round(area.x + (area.width - 200) / 2), y: area.y + 12,
    frame: false, transparent: true, resizable: false, focusable: false, skipTaskbar: true, show: false, alwaysOnTop: true, fullscreenable: false,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, spellcheck: false } });
  pill = window;
  window.setAlwaysOnTop(true, "screen-saver");
  window.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  window.webContents.on("will-navigate", (event) => event.preventDefault());
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.on("page-title-updated", (event, title) => { event.preventDefault(); if (title.startsWith("stop:")) stop(); });
  void window.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(PILL_PAGE)}`).then(() => {
    if (window.isDestroyed()) return;
    void window.webContents.executeJavaScript(`window.start(${since})`).catch(() => {});
    window.showInactive();
  });
}

/** The real platform: Electron's main-process APIs. The only computer module that imports Electron. */
export function electronPlatform(env: NodeJS.ProcessEnv): ComputerPlatform {
  const stub = stubDriverFor(env);
  // A stub screen never registers a real global shortcut or holds the display awake, and records a
  // drawn picture and a tone instead of the screen and the microphone.
  if (stub) return { ...memoryPlatform(stub), recordScreen: (options) => recordScreen({ ...options, synthetic: true }), recordingPill };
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
    pointerBox: (options) => pointerBox(options),
    recordingPill,
    recordScreen: (options) => recordScreen({ ...options, synthetic: false }),
    focusApp: () => { const main = BrowserWindow.getAllWindows().find((entry) => entry.getTitle().startsWith("exp-code")); if (main) { if (main.isMinimized()) main.restore(); main.show(); main.focus(); } },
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
      void pointer.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(`<!doctype html><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><style>html,body{margin:0;background:transparent;font:600 11px -apple-system,system-ui,sans-serif}div{display:flex;align-items:center;gap:6px}i{width:12px;height:12px;border-radius:50%;background:#148245;box-shadow:0 0 0 3px #fff}span{padding:2px 6px;border-radius:6px;background:#0a0a0a;color:#fff}</style><div><i></i><span>${name}</span></div>`)}`);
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
