import type { BrowserInput, PanelState, ScreencastFrame } from "./api.js";

/** IPC channels between the main process and a floating window (its preload is `browser-pip-preload`). */
export const PIP_CHANNEL = "crew-browser-pip";
export const PIP_FRAME = `${PIP_CHANNEL}:frame`;
export const PIP_STATE = `${PIP_CHANNEL}:state`;

/** What the floating window's buttons and input ask for. */
export type PipAction = { type: "take" } | { type: "handBack" } | { type: "close" } | { type: "input"; event: BrowserInput };
/** What the floating window shows besides the picture. */
export interface PipView { title: string; status: string; holds: boolean; canTake: boolean }

export interface PipWebContents {
  id: number;
  send(channel: string, payload: unknown): void;
  on(event: "will-navigate" | "will-redirect", listener: (event: { preventDefault(): void }, url: string) => void): unknown;
  on(event: "will-attach-webview", listener: (event: { preventDefault(): void }) => void): unknown;
  setWindowOpenHandler(handler: () => { action: "deny" }): void;
}
export interface PipBrowserWindow {
  webContents: PipWebContents;
  loadURL(url: string): Promise<void>;
  on(event: "closed", listener: () => void): unknown;
  setAlwaysOnTop(flag: boolean, level?: "floating"): void;
  focus(): void;
  close(): void;
  isDestroyed(): boolean;
}
export interface PipSession {
  setPermissionRequestHandler(handler: (contents: unknown, permission: string, callback: (granted: boolean) => void) => void): void;
  setPermissionCheckHandler(handler: () => boolean): void;
  setDevicePermissionHandler?(handler: () => boolean): void;
}
/** The Electron pieces a floating window uses, injected for tests. */
export interface PipElectron {
  BrowserWindow: new (options: Record<string, unknown>) => PipBrowserWindow;
  session: { fromPartition(partition: string, options?: { cache: boolean }): PipSession };
  /** Messages from every window's preload on `PIP_CHANNEL`, with the sender's webContents id. */
  listen(listener: (senderId: number, message: unknown) => void): void;
  /** The built preload script's path. */
  preload: string;
}

/** Checks a message from a floating window: one of the known actions, with bounded input. */
export function parsePipAction(message: unknown): PipAction | null {
  if (!message || typeof message !== "object") return null;
  const value = message as { type?: unknown; event?: unknown };
  if (value.type === "take" || value.type === "handBack" || value.type === "close") return { type: value.type };
  if (value.type !== "input" || !value.event || typeof value.event !== "object") return null;
  const event = value.event as Record<string, unknown>;
  const point = typeof event.x === "number" && typeof event.y === "number" && Number.isFinite(event.x) && Number.isFinite(event.y);
  const button = event.button === "left" || event.button === "right" || event.button === "middle" ? event.button : "left";
  switch (event.type) {
    case "down": case "up": return point ? { type: "input", event: { type: event.type, x: event.x as number, y: event.y as number, button, clicks: Math.max(1, Math.min(3, Number(event.clicks) || 1)) } } : null;
    case "move": return point ? { type: "input", event: { type: "move", x: event.x as number, y: event.y as number } } : null;
    case "wheel": return point && typeof event.dx === "number" && typeof event.dy === "number" ? { type: "input", event: { type: "wheel", x: event.x as number, y: event.y as number, dx: event.dx, dy: event.dy } } : null;
    case "keydown": case "keyup": return typeof event.key === "string" && event.key.length > 0 && event.key.length <= 32 ? { type: "input", event: { type: event.type, key: event.key } } : null;
    default: return null;
  }
}

/** The floating window's status line and button, from its browser's state. */
export function pipView(title: string, state: PanelState | null): PipView {
  const control = state?.control;
  const running = state?.status === "running";
  const status = !running ? state?.status === "asleep" ? "Closed after sitting unused" : state?.status === "crashed" ? "Disconnected" : "Starting..."
    : control?.state === "user" ? "You're using the browser"
    : control?.state === "taking" || control?.state === "waiting" ? "Taking control..."
    : control?.state === "bot" ? `${control.botName ?? "The bot"} has control`
    : "Watching";
  return { title, status, holds: control?.state === "user", canTake: running && control?.state !== "connecting" };
}

const PAGE = `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Browser</title>
<style>
:root{color-scheme:light dark;--ink:light-dark(#0a0a0a,#f2f2f2);--muted:light-dark(#6b6e6b,#b3b3b3);--surface:light-dark(#fff,#1a1a1a);--sunken:light-dark(#f4f4f4,#111);--line:light-dark(#e0e0e0,rgb(255 255 255/.16));--accent:light-dark(#148245,#4cc47a);--accent-fill:light-dark(#148245,#1d7f47);--on-accent:#fff}
*{box-sizing:border-box}html,body{margin:0;height:100%;overflow:hidden;background:var(--surface);color:var(--ink);font:13px -apple-system,system-ui,sans-serif}
body{display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:8px;height:40px;padding:0 6px 0 12px;border-bottom:1px solid var(--line);-webkit-app-region:drag;user-select:none}
header strong{font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
header span{color:var(--muted);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1;min-width:0}
button{-webkit-app-region:no-drag;font:inherit;color:inherit;background:transparent;border:1px solid var(--line);border-radius:6px;height:28px;padding:0 10px;font-weight:500;cursor:default}
button:hover{background:var(--sunken)}button:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
button.primary{background:var(--accent-fill);border-color:var(--accent-fill);color:var(--on-accent)}
button.close{border:0;width:28px;padding:0;font-size:16px;font-weight:400;line-height:1}
main{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;background:var(--sunken);outline:none}
main[data-holds]{box-shadow:inset 0 0 0 1px var(--accent)}
img{max-width:100%;max-height:100%;object-fit:contain;display:block;user-select:none;-webkit-user-drag:none}
p{color:var(--muted);margin:0}
</style>
<header><strong id="title"></strong><span id="status" role="status" aria-live="polite"></span><button id="control" type="button">Take control</button><button id="close" class="close" type="button" aria-label="Close the floating view" title="Close">&#xd7;</button></header>
<main id="stage" tabindex="0"><p id="empty">Opening the live browser...</p><img id="page" alt="Live page" hidden draggable="false"></main>
<script>
const $=(id)=>document.getElementById(id);let view={holds:false,canTake:false},size={width:1,height:1};
const send=(action)=>window.pip.send(action);
window.pip.onState((next)=>{view=next;$("title").textContent=next.title;document.title=next.title;$("status").textContent=next.status;const b=$("control");b.textContent=next.holds?"Hand back":"Take control";b.className=next.holds?"primary":"";b.disabled=!next.holds&&!next.canTake;if(next.holds)$("stage").setAttribute("data-holds","");else $("stage").removeAttribute("data-holds")});
window.pip.onFrame((frame)=>{size=frame;const img=$("page");img.src="data:image/jpeg;base64,"+frame.data;img.hidden=false;$("empty").hidden=true});
$("control").onclick=()=>send({type:view.holds?"handBack":"take"});$("close").onclick=()=>send({type:"close"});
const at=(e)=>{const box=$("page").getBoundingClientRect();return{x:Math.max(0,Math.min(size.width,(e.clientX-box.left)*size.width/box.width)),y:Math.max(0,Math.min(size.height,(e.clientY-box.top)*size.height/box.height))}};
const button=(b)=>b===1?"middle":b===2?"right":"left";
$("page").addEventListener("pointerdown",(e)=>{if(!view.holds)return;e.preventDefault();$("stage").focus();e.target.setPointerCapture(e.pointerId);send({type:"input",event:{type:"down",...at(e),button:button(e.button),clicks:e.detail||1}})});
$("page").addEventListener("pointerup",(e)=>{if(!view.holds)return;send({type:"input",event:{type:"up",...at(e),button:button(e.button),clicks:e.detail||1}})});
let moving=0;$("page").addEventListener("pointermove",(e)=>{if(!view.holds||moving)return;moving=requestAnimationFrame(()=>{moving=0});send({type:"input",event:{type:"move",...at(e)}})});
$("page").addEventListener("wheel",(e)=>{if(!view.holds)return;e.preventDefault();send({type:"input",event:{type:"wheel",...at(e),dx:e.deltaX,dy:e.deltaY}})},{passive:false});
$("page").addEventListener("contextmenu",(e)=>e.preventDefault());
for(const type of ["keydown","keyup"])$("stage").addEventListener(type,(e)=>{if(!view.holds||e.isComposing||e.key.length>32)return;e.preventDefault();send({type:"input",event:{type,key:e.key}})});
</script>`;

export const pipPageUrl = (): string => `data:text/html;charset=utf-8,${encodeURIComponent(PAGE)}`;

interface Open { window: PipBrowserWindow; key: string; title: string; contentsId: number }

/**
 * The floating view of a bot's browser: a small, frameless, always-on-top window you can move, showing
 * the live picture, with Take control / Hand back and Close. Sandboxed, without Node, in its own
 * in-memory session that grants nothing; it never navigates or opens windows. Frames reach it only
 * through its preload's listener, and it can only send the actions `parsePipAction` accepts.
 */
export class PipWindows {
  private readonly open = new Map<string, Open>();
  private listening = false;
  constructor(private readonly electron: () => Promise<PipElectron>, private readonly deps: {
    act(botId: string, action: PipAction): Promise<void>;
    changed(botIds: string[]): void;
  }) {}

  bots(): string[] { return [...this.open.keys()]; }
  isOpen(botId: string): boolean { return this.open.has(botId); }

  /** Opens the window of a bot's browser, or focuses it. False when it was already open. */
  async show(botId: string, key: string, title: string, state: PanelState | null): Promise<boolean> {
    const existing = this.open.get(botId);
    if (existing && !existing.window.isDestroyed()) { existing.window.focus(); return false; }
    const electron = await this.electron();
    if (!this.listening) {
      this.listening = true;
      electron.listen((senderId, message) => {
        const entry = [...this.open].find(([, value]) => value.contentsId === senderId);
        const action = parsePipAction(message);
        if (!entry || !action) return;
        void this.deps.act(entry[0], action).catch(() => {});
      });
    }
    const session = electron.session.fromPartition(`exp-crew-pip-${Date.now()}-${Math.random().toString(36).slice(2)}`, { cache: false });
    session.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
    session.setPermissionCheckHandler(() => false);
    session.setDevicePermissionHandler?.(() => false);
    const window = new electron.BrowserWindow({
      title, width: 480, height: 332, minWidth: 320, minHeight: 220, frame: false, resizable: true, movable: true, alwaysOnTop: true,
      fullscreenable: false, skipTaskbar: false, show: true, autoHideMenuBar: true,
      webPreferences: { session, preload: electron.preload, sandbox: true, contextIsolation: true, nodeIntegration: false, nodeIntegrationInSubFrames: false,
        webviewTag: false, webSecurity: true, allowRunningInsecureContent: false, spellcheck: false, navigateOnDragDrop: false },
    });
    window.setAlwaysOnTop(true, "floating");
    const url = pipPageUrl();
    const stay = (event: { preventDefault(): void }, next: string) => { if (next !== url) event.preventDefault(); };
    window.webContents.on("will-navigate", stay);
    window.webContents.on("will-redirect", stay);
    window.webContents.on("will-attach-webview", (event) => event.preventDefault());
    window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
    const entry: Open = { window, key, title, contentsId: window.webContents.id };
    this.open.set(botId, entry);
    window.on("closed", () => {
      if (this.open.get(botId) !== entry) return;
      this.open.delete(botId);
      void this.deps.act(botId, { type: "close" }).catch(() => {});
      this.deps.changed(this.bots());
    });
    this.deps.changed(this.bots());
    await window.loadURL(url);
    if (!window.isDestroyed()) window.webContents.send(PIP_STATE, pipView(title, state));
    return true;
  }

  close(botId: string): void {
    const entry = this.open.get(botId);
    if (!entry) return;
    this.open.delete(botId);
    if (!entry.window.isDestroyed()) entry.window.close();
    this.deps.changed(this.bots());
  }
  closeAll(): void { for (const botId of this.bots()) this.close(botId); }

  /** Sends a live picture to the windows showing that browser. */
  frame(frame: ScreencastFrame): void {
    for (const entry of this.open.values()) if (entry.key === frame.key && !entry.window.isDestroyed()) entry.window.webContents.send(PIP_FRAME, frame);
  }
  state(state: PanelState): void {
    for (const entry of this.open.values()) if (entry.key === state.key && !entry.window.isDestroyed()) entry.window.webContents.send(PIP_STATE, pipView(entry.title, state));
  }
}
