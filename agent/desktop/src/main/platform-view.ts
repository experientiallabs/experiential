import { WebContentsView, type BrowserWindow, type Session } from "electron";
import type { Destination, PlatformAccount, ShellState } from "../shared.js";

const BAR_HEIGHT = 48;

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

export class PlatformView {
  readonly view: WebContentsView;
  destination: Destination = "chat";
  private error: string | null = null;
  private lastSite: string;
  private started = false;
  private loginPending = false;
  private forgetHistory = false;
  private refreshTimer?: NodeJS.Timeout;

  constructor(private window: BrowserWindow, private origin: string, partition: Session,
    private getAccount: () => PlatformAccount | null, private checkAccount: () => Promise<unknown>, private changed: () => void) {
    this.lastSite = origin + "/usage";
    partition.setPermissionRequestHandler((_wc, _permission, answer) => answer(false));
    partition.setPermissionCheckHandler(() => false);
    partition.setDevicePermissionHandler(() => false);
    partition.setDisplayMediaRequestHandler((_request, answer) => answer({}));
    this.view = new WebContentsView({ webPreferences: { session: partition, sandbox: true, contextIsolation: true,
      nodeIntegration: false, nodeIntegrationInSubFrames: false, webviewTag: false, webSecurity: true, navigateOnDragDrop: false } });
    const contents = this.view.webContents;
    contents.on("will-attach-webview", (event) => event.preventDefault());
    const guard = (event: Electron.Event<{ url: string; isMainFrame: boolean }>) => {
      const route = platformRoute(event.url, this.origin);
      if (event.isMainFrame && route === "chat") {
        event.preventDefault();
        this.show("chat");
      } else if (route === "blocked" && !(event.url === "about:blank" && !event.isMainFrame)) {
        event.preventDefault();
      }
    };
    contents.on("will-frame-navigate", guard);
    contents.on("will-redirect", guard);
    contents.setWindowOpenHandler(({ url }) => {
      const route = platformRoute(url, origin);
      if (route === "chat") this.show("chat");
      else if (route === "site" || route === "external") this.load(url);
      return { action: "deny" };
    });
    contents.on("did-navigate", (_event, url) => this.arrived(url));
    contents.on("did-navigate-in-page", (_event, url, main) => { if (main) this.arrived(url); });
    contents.on("did-finish-load", () => this.scheduleCheck());
    contents.on("did-fail-load", (_e, code, _message, _url, main) => {
      if (main && code !== -3) this.failed();
    });
    contents.on("render-process-gone", () => this.failed());
    window.contentView.addChildView(this.view);
    this.view.setVisible(false);
    window.on("resize", () => this.resize());
    window.on("focus", () => this.scheduleCheck());
    const cookieChanged = (_event: Electron.Event, cookie: Electron.Cookie) => {
      const host = new URL(this.origin).hostname;
      const domain = cookie.domain?.replace(/^\./, "");
      if (domain && (domain === host || host.endsWith("." + domain))) this.scheduleCheck();
    };
    partition.cookies.on("changed", cookieChanged);
    window.once("closed", () => {
      if (this.refreshTimer) clearTimeout(this.refreshTimer);
      partition.cookies.removeListener("changed", cookieChanged);
      if (!contents.isDestroyed()) contents.close();
    });
  }
  state(): ShellState {
    const url = this.view.webContents.getURL();
    return { destination: this.destination, platformError: this.error, account: this.getAccount(),
      platformHost: url.startsWith("https:") || url.startsWith("http:") ? new URL(url).host : new URL(this.origin).host,
      canGoBack: this.view.webContents.navigationHistory.canGoBack() };
  }
  private scheduleCheck(): void {
    clearTimeout(this.refreshTimer);
    this.refreshTimer = setTimeout(() => { void this.checkAccount().catch(() => {}); }, 180);
  }
  private arrived(url: string): void {
    if (this.forgetHistory) {
      this.view.webContents.navigationHistory.clear();
      this.forgetHistory = false;
    }
    const route = platformRoute(url, this.origin);
    if (route === "chat") {
      // Next.js client-side navigation commits without a cancellable navigation event.
      // Restore the previous website entry while Chat keeps its existing renderer.
      this.show("chat");
      const history = this.view.webContents.navigationHistory;
      const previous = history.getAllEntries()[history.getActiveIndex() - 1];
      if (previous && platformRoute(previous.url, this.origin) === "site") history.goBack();
      else this.load(this.lastSite);
      return;
    }
    if (route === "site") this.lastSite = url;
    this.error = null;
    this.updateVisibility();
    this.changed();
    this.scheduleCheck();
  }
  private failed(): void {
    this.error = "The platform page could not load. Check your connection and try again.";
    this.updateVisibility();
    this.changed();
  }
  private load(url: string): void {
    this.started = true;
    this.error = null;
    this.updateVisibility();
    // did-fail-load owns the visible error, including retries and Chromium's cancelled navigations.
    void this.view.webContents.loadURL(url).catch(() => {});
  }
  resize(): void {
    if (this.window.isDestroyed()) return;
    const [width, height] = this.window.getContentSize();
    const top = Math.round(BAR_HEIGHT * this.window.webContents.getZoomFactor());
    this.view.setBounds({ x: 0, y: top, width: width!, height: Math.max(0, height! - top) });
  }
  private updateVisibility(): void {
    this.resize();
    this.view.setVisible(this.destination === "platform" && !this.error);
  }
  show(destination: Destination): void {
    if (destination !== "chat" && destination !== "platform") throw new Error("Unknown desktop destination.");
    this.destination = destination;
    if (destination === "chat") this.loginPending = false;
    if (destination === "platform" && !this.started) this.load(this.lastSite);
    this.updateVisibility();
    if (destination === "platform" && !this.error) this.view.webContents.focus();
    else this.window.webContents.focus();
    this.changed();
    this.scheduleCheck();
  }
  retry(): void { this.load(this.lastSite); this.changed(); }
  back(): void {
    const history = this.view.webContents.navigationHistory;
    if (this.destination === "platform" && history.canGoBack()) history.goBack();
  }
  signIn(): void {
    this.loginPending = true;
    this.load(this.origin + "/signin?next=%2Fusage");
    this.show("platform");
  }
  chooseOrganization(): void {
    this.load(this.origin + "/orgs");
    this.show("platform");
  }
  accountChanged(): void {
    if (this.loginPending && this.getAccount()?.organization) {
      this.loginPending = false;
      this.show("chat");
    } else this.changed();
  }
  signedOut(): void {
    this.loginPending = false;
    this.forgetHistory = true;
    this.lastSite = this.origin + "/usage";
    if (this.started) this.load(this.lastSite);
    this.show("chat");
  }
}
