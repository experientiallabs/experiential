import { BrowserWindow, nativeTheme, session, type Session, type WebContents } from "electron";
import { isAppHost, LOCAL_APP_SCHEME, localAppServer } from "./local-apps-serve.js";

/**
 * Electron's side of local apps: the `crew-app:` scheme, the frames that show pages in the app
 * window, and each saved app's own window. An app window has no preload and no Node, its own
 * storage, no permissions and no network; it can move only between its own pages.
 */

/** Registered with the app's own scheme before the app is ready. */
export const localAppSchemePrivileges = { scheme: LOCAL_APP_SCHEME, privileges: { standard: true, secure: true } } as const;

const served = new WeakSet<Session>();
const windows = new Map<string, BrowserWindow>();

/** The window's own frame pages: `exp-code://preview/...` and `exp-code://frame/...`. */
const APP_FRAMES = /^exp-code:\/\/(preview|frame)\//;

function hostOf(url: string): string | null {
  try { const parsed = new URL(url); return parsed.protocol === `${LOCAL_APP_SCHEME}:` ? parsed.hostname : null; } catch { return null; }
}

/** Only pages and frames of `crew-app:`; every other request from the session is cancelled. */
function denyNetwork(ses: Session, allowed: (host: string) => boolean): void {
  ses.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  ses.setPermissionCheckHandler(() => false);
  ses.webRequest.onBeforeRequest((details, callback) => {
    const host = hostOf(details.url);
    callback({ cancel: !(details.url.startsWith("data:") || details.url.startsWith("blob:") || details.url.startsWith("devtools:") || (host !== null && allowed(host))) });
  });
}

/**
 * Serves local app pages to the app window's frames (previews, the app view, thumbnails and chat
 * apps). A frame may navigate only to another `crew-app:` page; the window closes app windows when it
 * goes away.
 */
export function serveLocalAppFrames(ses: Session, contents: WebContents): void {
  if (!served.has(ses)) {
    served.add(ses);
    ses.protocol.handle(LOCAL_APP_SCHEME, (request) => request.method === "GET" ? localAppServer.respond(request.url) : Promise.resolve(new Response("", { status: 405 })));
  }
  contents.on("will-frame-navigate", (event) => {
    // Besides app pages, the window's own sandboxed frames: reply previews and Crew widgets (served by main/index.ts).
    if (!event.isMainFrame && hostOf(event.url) === null && !APP_FRAMES.test(event.url)) event.preventDefault();
  });
  contents.once("destroyed", () => { for (const window of windows.values()) if (!window.isDestroyed()) window.close(); });
}

/** Opens a saved app in its own window, or brings its window forward and shows `url`. */
export async function openLocalAppWindow(id: string, title: string, url: string, size?: { width: number; height: number } | null, resized?: (size: { width: number; height: number }) => void): Promise<void> {
  const open = windows.get(id);
  if (open && !open.isDestroyed()) {
    open.setTitle(title);
    if (open.webContents.getURL() !== url) await open.loadURL(url);
    open.show(); open.focus();
    return;
  }
  const allowed = (host: string) => isAppHost(host, id);
  const ses = session.fromPartition(`persist:crew-app-${id}`);
  if (!served.has(ses)) {
    served.add(ses);
    denyNetwork(ses, allowed);
    ses.protocol.handle(LOCAL_APP_SCHEME, (request) => request.method === "GET" ? localAppServer.respond(request.url, allowed) : Promise.resolve(new Response("", { status: 405 })));
  }
  // Each app opens at the size it was last left at (local-app-launchers.ts keeps the newest 20).
  const window = new BrowserWindow({ width: size?.width ?? 1040, height: size?.height ?? 760, minWidth: 360, minHeight: 280, title, show: false, backgroundColor: nativeTheme.shouldUseDarkColors ? "#1a1a1a" : "#ffffff",
    webPreferences: { session: ses, sandbox: true, contextIsolation: true, nodeIntegration: false, nodeIntegrationInSubFrames: false, webviewTag: false, spellcheck: false, navigateOnDragDrop: false },
  });
  windows.set(id, window);
  window.on("closed", () => { if (windows.get(id) === window) windows.delete(id); });
  window.on("close", () => { if (!window.isMinimized() && !window.isFullScreen()) resized?.(window.getNormalBounds()); });
  // The window keeps the app's name in its title bar, whatever the page calls itself.
  window.on("page-title-updated", (event) => event.preventDefault());
  const stay = (event: { preventDefault(): void; url: string }) => {
    const host = hostOf(event.url);
    if (host === null || !allowed(host)) event.preventDefault();
  };
  window.webContents.on("will-navigate", stay);
  window.webContents.on("will-frame-navigate", stay);
  window.webContents.on("will-redirect", stay);
  window.webContents.on("will-attach-webview", (event) => event.preventDefault());
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.once("ready-to-show", () => window.show());
  await window.loadURL(url);
}

/** Shows an app's new version in its window, if one is open. */
export function reloadLocalAppWindow(id: string, url: string): void {
  const window = windows.get(id);
  if (window && !window.isDestroyed() && window.webContents.getURL() !== url) void window.loadURL(url).catch(() => {});
}

export function closeLocalAppWindow(id: string): void {
  const window = windows.get(id);
  if (window && !window.isDestroyed()) window.close();
}

/** Forgets a removed app's storage (its pages may have kept data in their own local storage). */
export async function clearLocalAppStorage(id: string): Promise<void> {
  closeLocalAppWindow(id);
  await session.fromPartition(`persist:crew-app-${id}`).clearStorageData();
}
