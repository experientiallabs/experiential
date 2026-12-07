import { ipcMain, type BrowserWindow, type IpcMainEvent, type Rectangle, type WebContentsView } from "electron";
import type { Destination, PlatformAccount, ShellState } from "../shared.js";

/** Classify top-level routes before allowing Chromium to load or hand them to the local UI. */
export function platformRoute(value: string, origin: string): "chat" | "site" | "external" | "blocked" {
  let url: URL;
  try { url = new URL(value); } catch { return "blocked"; }
  if (url.username || url.password) return "blocked";
  if (url.origin === origin && ["https:", "http:"].includes(url.protocol)) {
    return /^\/chat\/?$/.test(url.pathname) ? "chat" : "site";
  }
  return url.protocol === "https:" ? "external" : "blocked";
}

/** The live website owns the whole window. The local view covers only its Chat outlet. */
export class PlatformView {
  private error: string | null = null;
  private lastSite: string;
  private refreshTimer?: NodeJS.Timeout;
  private clearHistory = false;
  private navigating = false;
  private appearance: ShellState["appearance"] = null;
  private bounds: Rectangle | null = null;

  constructor(private window: BrowserWindow, private chat: WebContentsView, private origin: string,
    private getAccount: () => PlatformAccount | null, private checkAccount: () => Promise<unknown>,
    beforeSignOut: () => Promise<void>, private changed: () => void) {
    this.lastSite = origin + "/usage";
    const site = window.webContents;
    const partition = site.session;
    partition.setPermissionRequestHandler((_wc, _permission, answer) => answer(false));
    partition.setPermissionCheckHandler(() => false);
    partition.setDevicePermissionHandler(() => false);
    partition.setDisplayMediaRequestHandler((_request, answer) => answer({}));
    partition.webRequest.onBeforeSendHeaders({ urls: [origin + "/*"] }, (details, done) => {
      const headers = details.requestHeaders;
      if (details.webContentsId === site.id) {
        if (platformRoute(details.url, origin) === "chat") headers["X-EXP-Code-Shell"] = "1";
        if (details.method === "POST" && new URL(details.url).pathname === "/auth/sign-out" &&
            details.frame === site.mainFrame && details.initiatorOrigin === origin) {
          headers["X-EXP-Code-Desktop"] = "1";
          void beforeSignOut().finally(() => done({ requestHeaders: headers }));
          return;
        }
      }
      done({ requestHeaders: headers });
    });
    site.on("will-attach-webview", (event) => event.preventDefault());
    const guard = (event: Electron.Event<{ url: string; isMainFrame: boolean }>) => {
      if (platformRoute(event.url, origin) === "blocked" && !(event.url === "about:blank" && !event.isMainFrame)) event.preventDefault();
    };
    site.on("will-frame-navigate", guard);
    site.on("will-redirect", guard);
    site.setWindowOpenHandler(({ url }) => {
      if (platformRoute(url, origin) !== "blocked") this.load(url);
      return { action: "deny" };
    });
    site.on("did-start-navigation", (event) => {
      if (event.isMainFrame && !event.isSameDocument) { this.navigating = true; this.hide(); }
    });
    site.on("did-navigate", (_event, url) => this.arrived(url));
    site.on("did-navigate-in-page", (_event, url, main) => { if (main) this.arrived(url); });
    site.on("did-stop-loading", () => {
      // Downloads, HTTP 204s, and canceled loads can finish without committing a
      // new document. Remeasure the page Chromium actually kept on screen.
      if (this.navigating && !site.isLoadingMainFrame()) {
        this.navigating = false;
        site.send("platform:measure");
      }
    });
    site.on("dom-ready", () => site.send("platform:measure"));
    site.on("did-finish-load", () => this.scheduleCheck());
    site.on("did-fail-load", (_event, code, _message, _url, main) => { if (main && code !== -3) this.failed(); });
    site.on("render-process-gone", () => this.failed());
    window.on("page-title-updated", (event) => event.preventDefault());
    window.on("resize", () => { this.place(); site.send("platform:measure"); });
    window.on("focus", () => this.scheduleCheck());
    window.contentView.addChildView(chat);
    this.hide();
    const layout = (event: IpcMainEvent, value: Rectangle | null, colors: NonNullable<ShellState["appearance"]> | null) => {
      if (this.navigating || event.sender !== site || !event.senderFrame || event.senderFrame !== site.mainFrame ||
          platformRoute(event.senderFrame.url, origin) !== "chat") return;
      if (colors && (colors.theme === "light" || colors.theme === "dark")) {
        const hex = (value: unknown) => typeof value === "string" && /^#[a-f\d]{6}$/i.test(value) ? value : null;
        const accent = hex(colors.accent), danger = hex(colors.danger);
        if (colors.theme !== this.appearance?.theme || accent !== this.appearance.accent || danger !== this.appearance.danger) {
          this.appearance = { theme: colors.theme, accent, danger };
          this.changed();
        }
      }
      this.bounds = value && [value.x, value.y, value.width, value.height].every(Number.isFinite) ? value : null;
      this.place();
    };
    ipcMain.on("platform:chat-layout", layout);
    const cookieChanged = (_event: Electron.Event, cookie: Electron.Cookie) => {
      const host = new URL(origin).hostname;
      const domain = cookie.domain?.replace(/^\./, "");
      if (domain && (domain === host || host.endsWith("." + domain))) this.scheduleCheck();
    };
    partition.cookies.on("changed", cookieChanged);
    window.once("closed", () => {
      clearTimeout(this.refreshTimer);
      ipcMain.removeListener("platform:chat-layout", layout);
      partition.cookies.removeListener("changed", cookieChanged);
      if (!chat.webContents.isDestroyed()) chat.webContents.close();
    });
  }
  state(): ShellState { return { platformError: this.error, appearance: this.appearance, account: this.getAccount() }; }
  private scheduleCheck(): void {
    clearTimeout(this.refreshTimer);
    this.refreshTimer = setTimeout(() => { void this.checkAccount().catch(() => {}); }, 180);
  }
  private arrived(url: string): void {
    this.navigating = false;
    const site = this.window.webContents;
    const route = platformRoute(url, this.origin);
    if (this.clearHistory) { site.navigationHistory.clear(); this.clearHistory = false; }
    if (route === "site" && !/^\/(?:auth\/|signin(?:\/|$))/.test(new URL(url).pathname)) this.lastSite = url;
    this.error = null;
    this.hide();
    this.window.setTitle(route === "external" ? new URL(url).host + " | EXP Code" : "EXP Code");
    site.send("platform:measure");
    this.changed();
    this.scheduleCheck();
  }
  private hide(): void { this.bounds = null; this.chat.setVisible(false); }
  private failed(): void {
    this.error = "The platform could not load. Check your connection and try again.";
    this.place();
    this.changed();
  }
  private place(): void {
    if (this.window.isDestroyed()) return;
    const [width, height] = this.window.getContentSize() as [number, number];
    if (this.error) {
      this.chat.setBounds({ x: 0, y: 0, width, height });
      this.chat.setVisible(true);
      return;
    }
    const b = this.bounds;
    if (!b || platformRoute(this.window.webContents.getURL(), this.origin) !== "chat") { this.chat.setVisible(false); return; }
    const zoom = this.window.webContents.getZoomFactor();
    const left = Math.max(0, Math.ceil(b.x * zoom)), top = Math.max(0, Math.ceil(b.y * zoom));
    const right = Math.min(width, Math.floor((b.x + b.width) * zoom)), bottom = Math.min(height, Math.floor((b.y + b.height) * zoom));
    if (right <= left || bottom <= top) { this.chat.setVisible(false); return; }
    this.chat.setBounds({ x: left, y: top, width: right - left, height: bottom - top });
    this.chat.setVisible(true);
  }
  private load(url: string): void {
    this.error = null;
    this.hide();
    this.changed();
    void this.window.loadURL(url).catch(() => {});
  }
  show(destination: Destination): void {
    if (destination !== "chat" && destination !== "platform") throw new Error("Unknown desktop destination.");
    this.load(destination === "chat" ? this.origin + "/chat" : this.lastSite);
  }
  focusPane(): void {
    if (this.chat.getVisible() && !this.chat.webContents.isFocused()) this.chat.webContents.focus();
    else this.window.webContents.focus();
  }
  retry(): void { this.load(this.origin + "/chat"); }
  signIn(): void { this.load(this.origin + "/signin?next=%2Fchat"); }
  chooseOrganization(): void { this.load(this.origin + "/orgs"); }
  signedOut(): void { this.clearHistory = true; this.lastSite = this.origin + "/usage"; this.signIn(); }
}
