import type { TalkPanelView } from "../../crew-media.js";

/** The link the panel's one action navigates to; the window catches it and never leaves its page. */
export const TALK_OPEN_URL = "exp-talk:open";

const PAGE = `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Talk</title>
<style>
:root{color-scheme:light dark;--ink:light-dark(#0a0a0a,#f2f2f2);--muted:light-dark(#6b6e6b,#b3b3b3);--surface:light-dark(#fff,#1a1a1a);--line:light-dark(#e0e0e0,rgb(255 255 255/.16));--accent:light-dark(#148245,#4cc47a)}
*{box-sizing:border-box}html,body{margin:0;height:100%;overflow:hidden;background:transparent;font:13px/1.4 -apple-system,system-ui,sans-serif;color:var(--ink)}
a{display:flex;flex-direction:column;gap:4px;height:100%;padding:10px 14px;border:1px solid var(--line);border-radius:10px;background:var(--surface);color:inherit;text-decoration:none;cursor:default;overflow:hidden}
a:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
.head{display:flex;align-items:baseline;gap:8px;min-width:0}
.head strong{font-weight:500;white-space:nowrap}.head span{color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.dot{flex:none;width:8px;height:8px;border-radius:50%;background:var(--accent);align-self:center}.dot[data-off]{background:var(--muted)}
#heard{color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#answer{display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden;white-space:pre-wrap}
[hidden]{display:none!important}
</style>
<a id="panel" href="${TALK_OPEN_URL}"><div class="head"><span class="dot" id="dot"></span><strong id="name"></strong><span id="phase" role="status" aria-live="polite"></span></div><div id="heard"></div><div id="answer"></div></a>
<script>
const $=(id)=>document.getElementById(id);
window.render=(view)=>{$("name").textContent=view.name;$("phase").textContent=view.phase;$("panel").setAttribute("aria-label",view.open);
const h=$("heard");h.textContent=view.heard||"";h.hidden=!view.heard;const a=$("answer");a.textContent=view.answer||"";a.hidden=!view.answer;
if(view.live)$("dot").removeAttribute("data-off");else $("dot").setAttribute("data-off","")};
</script>`;
export const talkPageUrl = (): string => `data:text/html;charset=utf-8,${encodeURIComponent(PAGE)}`;

/** The Electron pieces the panel uses, injected for tests. */
export interface TalkElectron {
  createWindow(options: Record<string, unknown>): TalkWindow;
  /** Where the panel goes: the bottom center of the work area of the display under the pointer. */
  workArea(): { x: number; y: number; width: number; height: number };
}
export interface TalkWindow {
  loadURL(url: string): Promise<void>;
  showInactive(): void;
  hide(): void;
  isDestroyed(): boolean;
  setBounds(bounds: { x: number; y: number; width: number; height: number }): void;
  setAlwaysOnTop(flag: boolean, level?: "floating"): void;
  webContents: {
    executeJavaScript(code: string): Promise<unknown>;
    on(event: "will-navigate", listener: (event: { preventDefault(): void }, url: string) => void): unknown;
    setWindowOpenHandler(handler: () => { action: "deny" }): void;
  };
}

const WIDTH = 420, HEIGHT = 132, MARGIN = 48;

/**
 * The talk panel: while the talk key is held in any app, and after, a small box at the bottom of the
 * screen says what was heard and shows the bot's answer as it arrives. It never takes focus; clicking
 * it opens the chat in the app. A page of plain text, without Node or a preload; its one link is caught.
 */
export class TalkPanel {
  private window: TalkWindow | null = null;
  private loading: Promise<void> | null = null;
  private hideTimer: ReturnType<typeof setTimeout> | null = null;
  constructor(private readonly electron: () => TalkElectron, private readonly opened: () => void) {}

  /** Shows the panel with `view`; null hides it. `linger` hides it that many ms after this view. */
  async show(view: TalkPanelView | null, linger?: number): Promise<void> {
    if (this.hideTimer) { clearTimeout(this.hideTimer); this.hideTimer = null; }
    if (!view) { if (this.window && !this.window.isDestroyed()) this.window.hide(); return; }
    const window = await this.ensure();
    await window.webContents.executeJavaScript(`window.render(${JSON.stringify(view)})`).catch(() => {});
    if (window.isDestroyed()) return;
    const area = this.electron().workArea();
    window.setBounds({ x: Math.round(area.x + (area.width - WIDTH) / 2), y: Math.round(area.y + area.height - HEIGHT - MARGIN), width: WIDTH, height: HEIGHT });
    window.showInactive();
    if (linger) this.hideTimer = setTimeout(() => void this.show(null), linger);
  }

  private async ensure(): Promise<TalkWindow> {
    if (this.window && !this.window.isDestroyed()) { await this.loading; return this.window; }
    const window = this.electron().createWindow({
      title: "Talk", width: WIDTH, height: HEIGHT, frame: false, transparent: true, resizable: false, movable: false, focusable: false,
      alwaysOnTop: true, skipTaskbar: true, show: false, hasShadow: true, fullscreenable: false,
      webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, javascript: true, webSecurity: true, spellcheck: false, navigateOnDragDrop: false },
    });
    window.setAlwaysOnTop(true, "floating");
    window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
    window.webContents.on("will-navigate", (event, url) => {
      event.preventDefault();
      if (url === TALK_OPEN_URL) { void this.show(null); this.opened(); }
    });
    this.window = window;
    this.loading = window.loadURL(talkPageUrl());
    await this.loading;
    return window;
  }
}
