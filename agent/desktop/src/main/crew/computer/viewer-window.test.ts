import { expect, it, vi } from "vitest";
import { lockViewerSession, viewerUrl, ViewerWindows, type ViewerElectron, type ViewerSession } from "./viewer-window.js";

function fakeSession() {
  const handlers: { request?: Parameters<ViewerSession["setPermissionRequestHandler"]>[0]; check?: Parameters<ViewerSession["setPermissionCheckHandler"]>[0] } = {};
  const session: ViewerSession = { setPermissionRequestHandler: (handler) => { handlers.request = handler; }, setPermissionCheckHandler: (handler) => { handlers.check = handler; }, setDevicePermissionHandler: vi.fn() };
  return { session, handlers };
}

it("allows keyboard and pointer lock, fullscreen and clipboard writes, from the viewer's own origin only", () => {
  const { session, handlers } = fakeSession();
  lockViewerSession(session, "http://127.0.0.1:4000");
  const ask = (permission: string, url: string) => { let granted = false; handlers.request!(null, permission, (value) => { granted = value; }, { requestingUrl: url }); return granted; };
  expect(ask("keyboardLock", "http://127.0.0.1:4000/viewer.html")).toBe(true);
  expect(ask("fullscreen", "http://127.0.0.1:4000/viewer.html")).toBe(true);
  expect(ask("media", "http://127.0.0.1:4000/viewer.html")).toBe(false);
  expect(ask("clipboard-read", "http://127.0.0.1:4000/viewer.html")).toBe(false);
  expect(ask("pointerLock", "http://127.0.0.1:4001/viewer.html")).toBe(false);
  expect(handlers.check!(null, "clipboard-sanitized-write", "http://127.0.0.1:4000")).toBe(true);
  expect(handlers.check!(null, "geolocation", "http://127.0.0.1:4000")).toBe(false);
});

it("keeps tokens and passwords in the fragment", () => {
  const url = viewerUrl("http://127.0.0.1:4000", [{ key: "a", name: "Nova's private desktop", token: "tok", password: "pw", viewOnly: true }]);
  expect(url).toBe("http://127.0.0.1:4000/viewer.html?name=Nova%27s+private+desktop&view_only=1#token=tok&password=pw");
});

it("opens a sandboxed window in its own session, refuses navigation and new windows, and reports when it closes", async () => {
  const listeners: Record<string, (...args: any[]) => void> = {};
  const contents: Record<string, (...args: any[]) => void> = {};
  let options: Record<string, any> = {};
  let openHandler: (() => { action: string }) | null = null;
  const partitions: string[] = [];
  const electron: ViewerElectron = {
    BrowserWindow: class {
      webContents = { on: (event: string, listener: (...args: any[]) => void) => { contents[event] = listener; }, setWindowOpenHandler: (handler: () => { action: "deny" }) => { openHandler = handler; } };
      constructor(value: Record<string, unknown>) { options = value; }
      async loadURL() {}
      on(event: string, listener: () => void) { listeners[event] = listener; }
      focus() {}
      close() { listeners.closed?.(); }
      isDestroyed() { return false; }
    } as unknown as ViewerElectron["BrowserWindow"],
    session: { fromPartition: (name) => { partitions.push(name); return fakeSession().session; } },
  };
  const windows = new ViewerWindows(async () => electron, () => "http://127.0.0.1:4000");
  const closed = vi.fn();
  const panes = [{ key: "a", name: "A", token: "t", password: "p", viewOnly: false }];
  expect(await windows.open(panes, "A", closed)).toBe(true);
  expect(options.webPreferences).toMatchObject({ sandbox: true, contextIsolation: true, nodeIntegration: false, webviewTag: false });
  expect(options.webPreferences.preload).toBeUndefined();
  expect(partitions[0]).toMatch(/^exp-crew-viewer-/);
  expect(openHandler!()).toEqual({ action: "deny" });
  const navigation = { preventDefault: vi.fn() };
  contents["will-navigate"]!(navigation, "https://example.com");
  expect(navigation.preventDefault).toHaveBeenCalled();
  expect(windows.isOpen("a")).toBe(true);
  expect(await windows.open(panes, "A", closed)).toBe(false);
  windows.close("a");
  expect(closed).toHaveBeenCalledTimes(1);
  expect(windows.isOpen("a")).toBe(false);
});
