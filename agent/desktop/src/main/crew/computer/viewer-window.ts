/** One desktop shown in a viewer window. */
export interface ViewerPane { key: string; name: string; token: string; password: string; viewOnly: boolean }

/** The few Electron pieces a viewer window uses, injected for tests. */
export interface ViewerElectron {
  BrowserWindow: new (options: Record<string, unknown>) => ViewerBrowserWindow;
  session: { fromPartition(partition: string, options?: { cache: boolean }): ViewerSession };
}
export interface ViewerBrowserWindow {
  loadURL(url: string): Promise<void>;
  on(event: "closed", listener: () => void): unknown;
  focus(): void;
  close(): void;
  isDestroyed(): boolean;
  webContents: {
    on(event: "will-navigate" | "will-redirect", listener: (event: { preventDefault(): void }, url: string) => void): unknown;
    on(event: "will-attach-webview", listener: (event: { preventDefault(): void }) => void): unknown;
    setWindowOpenHandler(handler: () => { action: "deny" }): void;
  };
}
export interface ViewerSession {
  setPermissionRequestHandler(handler: (contents: unknown, permission: string, callback: (granted: boolean) => void, details: { requestingUrl?: string }) => void): void;
  setPermissionCheckHandler(handler: (contents: unknown, permission: string, origin: string) => boolean): void;
  setDevicePermissionHandler?(handler: () => boolean): void;
  setDisplayMediaRequestHandler?(handler: null): void;
}

/** What the viewer page may ask for, from its own origin only: keyboard and pointer lock, fullscreen, writing the clipboard. */
export const VIEWER_PERMISSIONS: ReadonlySet<string> = new Set(["keyboardLock", "pointerLock", "fullscreen", "clipboard-sanitized-write"]);

/** Locks a viewer session down: only its own origin, only the permissions above, no devices. */
export function lockViewerSession(session: ViewerSession, origin: string): void {
  const sameOrigin = (url: string | undefined) => { try { return new URL(url ?? "").origin === origin; } catch { return false; } };
  session.setPermissionRequestHandler((_contents, permission, callback, details) => callback(VIEWER_PERMISSIONS.has(permission) && sameOrigin(details.requestingUrl)));
  session.setPermissionCheckHandler((_contents, permission, requestOrigin) => VIEWER_PERMISSIONS.has(permission) && sameOrigin(requestOrigin));
  session.setDevicePermissionHandler?.(() => false);
}

/** The page address: names and view-only in the query, tokens and passwords in the fragment (never sent to a server). */
export function viewerUrl(origin: string, panes: ViewerPane[]): string {
  const query = new URLSearchParams();
  for (const pane of panes) { query.append("name", pane.name); query.append("view_only", pane.viewOnly ? "1" : "0"); }
  const fragment = new URLSearchParams();
  for (const pane of panes) { fragment.append("token", pane.token); fragment.append("password", pane.password); }
  return `${origin}/viewer.html?${query.toString()}#${fragment.toString()}`;
}

/**
 * Viewer windows: a separate, sandboxed window per desktop (or two side by side), in its own
 * in-memory session with no Node, no preload, no navigation and no new windows.
 */
export class ViewerWindows {
  private readonly windows = new Map<string, ViewerBrowserWindow>();
  constructor(private readonly electron: () => Promise<ViewerElectron>, private readonly origin: () => string) {}

  isOpen(key: string): boolean { return [...this.windows.keys()].some((id) => id.split("|").includes(key)); }
  openKeys(): string[] { return [...new Set([...this.windows.keys()].flatMap((id) => id.split("|")))]; }

  /** Opens the window for these panes (`closed` runs once when it closes), or focuses the open one and returns false. */
  async open(panes: ViewerPane[], title: string, closed: () => void): Promise<boolean> {
    const id = panes.map((pane) => pane.key).join("|");
    const existing = this.windows.get(id);
    if (existing && !existing.isDestroyed()) { existing.focus(); return false; }
    const { BrowserWindow, session } = await this.electron();
    const origin = this.origin();
    const viewerSession = session.fromPartition(`exp-crew-viewer-${Date.now()}-${Math.random().toString(36).slice(2)}`, { cache: false });
    lockViewerSession(viewerSession, origin);
    const window = new BrowserWindow({
      title, width: panes.length > 1 ? 1600 : 1100, height: 760, minWidth: 640, minHeight: 420, show: true, autoHideMenuBar: true,
      webPreferences: { session: viewerSession, sandbox: true, contextIsolation: true, nodeIntegration: false, nodeIntegrationInSubFrames: false,
        webviewTag: false, webSecurity: true, allowRunningInsecureContent: false, spellcheck: false, navigateOnDragDrop: false },
    });
    const url = viewerUrl(origin, panes);
    const stay = (event: { preventDefault(): void }, next: string) => { if (next.split("#")[0] !== url.split("#")[0]) event.preventDefault(); };
    window.webContents.on("will-navigate", stay);
    window.webContents.on("will-redirect", stay);
    window.webContents.on("will-attach-webview", (event) => event.preventDefault());
    window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
    this.windows.set(id, window);
    window.on("closed", () => { if (this.windows.get(id) === window) this.windows.delete(id); closed(); });
    await window.loadURL(url);
    return true;
  }

  /** Closes every window showing this desktop. */
  close(key: string): void {
    for (const [id, window] of this.windows) if (id.split("|").includes(key) && !window.isDestroyed()) window.close();
  }
  closeAll(): void { for (const window of this.windows.values()) if (!window.isDestroyed()) window.close(); }
}
