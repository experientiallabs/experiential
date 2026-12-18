import type { PaneBounds, PaneState } from "./api.js";
import type { EgressGate } from "./egress.js";
import { framingRefusal } from "./framing.js";

/** The origin of the app's own pages: the window the native page is shown inside. */
export const APP_ORIGIN = "exp-code://app";

export interface PaneCookie { name: string; value: string; domain: string; path: string; expires: number; httpOnly: boolean; secure: boolean; sameSite: "Strict" | "Lax" | "None" }

export interface PaneWebContents {
  loadURL(url: string): Promise<void>;
  getURL(): string;
  setWindowOpenHandler(handler: (details: { url: string }) => { action: "deny" }): void;
  on(event: "will-navigate" | "will-redirect", listener: (event: { preventDefault(): void }, url: string) => void): unknown;
  on(event: "will-attach-webview", listener: (event: { preventDefault(): void }) => void): unknown;
  close(): void;
}
export interface PaneView {
  webContents: PaneWebContents;
  setBounds(bounds: PaneBounds): void;
  setVisible(visible: boolean): void;
}
type Callback<T> = (response: T) => void;
export interface PaneSession {
  setPermissionRequestHandler(handler: (contents: unknown, permission: string, callback: (granted: boolean) => void) => void): void;
  setPermissionCheckHandler(handler: () => boolean): void;
  webRequest: {
    onBeforeRequest(listener: (details: { url: string }, callback: Callback<{ cancel?: boolean }>) => void): void;
    onHeadersReceived(listener: (details: { url: string; resourceType: string; responseHeaders?: Record<string, string[]> }, callback: Callback<{ cancel?: boolean }>) => void): void;
  };
  cookies: { set(details: Record<string, unknown>): Promise<void> };
  clearStorageData(): Promise<void>;
}
/** The Electron pieces the native page uses, injected for tests. */
export interface PaneElectron {
  WebContentsView: new (options: Record<string, unknown>) => PaneView;
  session: { fromPartition(partition: string, options?: { cache: boolean }): PaneSession };
  /** The app window's content view, where the native page is placed; null while there is no window. */
  host(): { addChildView(view: PaneView): void; removeChildView(view: PaneView): void } | null;
}

/** Where a native page gets what it shows, for one browser. */
export interface PaneSource {
  /** The front tab's address in the bot's browser. */
  url(): string | null;
  /** The bot browser's cookies for an address (its sign-ins), copied in before the page loads. */
  cookies(url: string): Promise<PaneCookie[]>;
  egress: EgressGate;
  /** A link followed in the native page: the bot's browser goes there, and the native page follows it. */
  navigate(url: string): void;
}

interface Pane { view: PaneView; session: PaneSession; loaded: string | null; refused: string | null; visible: boolean; source: PaneSource }

const showable = (url: string | null): url is string => !!url && /^https?:\/\//i.test(url);

/**
 * The native page of each built-in browser: an Electron WebContentsView placed over the panel's live
 * area, showing the front tab's address in an in-memory session that holds a copy of the bot's
 * cookies. Sandboxed, no Node, no preload, no permissions, no new windows; every request passes the
 * bot browser's egress gate; a link followed in it is sent to the bot's browser, which stays the one
 * that acts. A site that refuses to be shown inside another app is not shown.
 */
export class NativePanes {
  private readonly panes = new Map<string, Pane>();
  constructor(private readonly electron: () => Promise<PaneElectron>, private readonly changed: (state: PaneState) => void) {}

  stateOf(key: string): PaneState {
    const pane = this.panes.get(key);
    return { key, url: pane?.loaded ?? null, refused: pane?.refused ?? null };
  }

  /** Hides a browser's native page (its panel is hidden or covered); it keeps what it shows. */
  hide(key: string): PaneState {
    const pane = this.panes.get(key);
    if (pane?.visible) { pane.visible = false; pane.view.setVisible(false); }
    return this.stateOf(key);
  }

  /** Shows the native page of a browser at these bounds (window CSS pixels), loading its front tab. */
  async place(key: string, bounds: PaneBounds, source: PaneSource): Promise<PaneState> {
    let pane = this.panes.get(key);
    const electron = await this.electron();
    const host = electron.host();
    if (!host) throw new Error("The app window is not open.");
    if (!pane) {
      pane = this.create(key, electron, source);
      host.addChildView(pane.view);
    }
    pane.source = source;
    pane.view.setBounds({ x: Math.round(bounds.x), y: Math.round(bounds.y), width: Math.max(0, Math.round(bounds.width)), height: Math.max(0, Math.round(bounds.height)) });
    pane.visible = true;
    pane.view.setVisible(true);
    await this.follow(key);
    return this.stateOf(key);
  }

  private create(key: string, electron: PaneElectron, source: PaneSource): Pane {
    const session = electron.session.fromPartition(`exp-crew-pane-${key.replace(/[^A-Za-z0-9-]/g, "")}-${Date.now()}`, { cache: false });
    session.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
    session.setPermissionCheckHandler(() => false);
    const view = new electron.WebContentsView({ webPreferences: { session, sandbox: true, contextIsolation: true, nodeIntegration: false, nodeIntegrationInSubFrames: false,
      webviewTag: false, webSecurity: true, allowRunningInsecureContent: false, spellcheck: false, navigateOnDragDrop: false } });
    const pane: Pane = { view, session, loaded: null, refused: null, visible: false, source };
    session.webRequest.onBeforeRequest((details, callback) => {
      const url = URL.parse(details.url);
      if (!url) { callback({ cancel: true }); return; }
      void pane.source.egress.check(url).then((reason) => callback({ cancel: reason !== null }), () => callback({ cancel: true }));
    });
    session.webRequest.onHeadersReceived((details, callback) => {
      if (details.resourceType === "mainFrame" && framingRefusal(details.responseHeaders ?? {}, details.url, APP_ORIGIN)) {
        pane.refused = details.url;
        callback({ cancel: true });
        this.changed(this.stateOf(key));
        return;
      }
      callback({});
    });
    // A followed link is the bot browser's navigation; the native page follows that browser.
    const follow = (event: { preventDefault(): void }, url: string) => {
      if (url === pane.loaded) return;
      event.preventDefault();
      if (showable(url)) pane.source.navigate(url);
    };
    view.webContents.on("will-navigate", follow);
    view.webContents.on("will-attach-webview", (event) => event.preventDefault());
    view.webContents.setWindowOpenHandler(({ url }) => { if (showable(url)) pane.source.navigate(url); return { action: "deny" }; });
    this.panes.set(key, pane);
    return pane;
  }

  /** Loads the front tab's address when it changed (called on each panel state of the browser). */
  async follow(key: string): Promise<void> {
    const pane = this.panes.get(key);
    if (!pane?.visible) return;
    const url = pane.source.url();
    if (url === pane.loaded) return;
    pane.loaded = url;
    pane.refused = null;
    this.changed(this.stateOf(key));
    if (!showable(url)) return;
    for (const cookie of await pane.source.cookies(url).catch(() => [])) {
      await pane.session.cookies.set({
        url, name: cookie.name, value: cookie.value, path: cookie.path, secure: cookie.secure, httpOnly: cookie.httpOnly,
        // A host-only cookie keeps no domain, so it stays host-only.
        ...(cookie.domain.startsWith(".") ? { domain: cookie.domain } : {}),
        ...(cookie.expires > 0 ? { expirationDate: cookie.expires } : {}),
        sameSite: cookie.sameSite === "None" ? "no_restriction" : cookie.sameSite === "Strict" ? "strict" : "lax",
      }).catch(() => {});
    }
    if (pane.loaded !== url) return;
    await pane.view.webContents.loadURL(url).catch(() => {});
  }

  /** Removes a browser's native page and forgets what it held. */
  async close(key: string): Promise<void> {
    const pane = this.panes.get(key);
    if (!pane) return;
    this.panes.delete(key);
    const electron = await this.electron().catch(() => null);
    electron?.host()?.removeChildView(pane.view);
    pane.view.webContents.close();
    await pane.session.clearStorageData().catch(() => {});
  }
  async closeAll(): Promise<void> { await Promise.all([...this.panes.keys()].map((key) => this.close(key))); }
}
