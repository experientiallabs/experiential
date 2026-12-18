import { expect, it } from "vitest";
import { EgressGate } from "./egress.js";
import { NativePanes, type PaneElectron, type PaneSource } from "./pane.js";

function fakeElectron() {
  const views: FakeView[] = [];
  const children = new Set<FakeView>();
  const cookies: Record<string, unknown>[] = [];
  let before: ((details: { url: string }, callback: (response: { cancel?: boolean }) => void) => void) | null = null;
  let headers: ((details: { url: string; resourceType: string; responseHeaders?: Record<string, string[]> }, callback: (response: { cancel?: boolean }) => void) => void) | null = null;
  let cleared = 0;
  class FakeView {
    bounds: unknown = null;
    visible = false;
    loads: string[] = [];
    closed = false;
    readonly handlers = new Map<string, (...args: never[]) => unknown>();
    readonly webContents = {
      loadURL: async (url: string) => { this.loads.push(url); },
      getURL: () => this.loads.at(-1) ?? "",
      setWindowOpenHandler: (handler: never) => { this.handlers.set("open", handler); },
      on: (event: string, handler: never) => { this.handlers.set(event, handler); },
      close: () => { this.closed = true; },
    };
    constructor(readonly options: Record<string, unknown>) { views.push(this); }
    setBounds(bounds: unknown) { this.bounds = bounds; }
    setVisible(visible: boolean) { this.visible = visible; }
  }
  const electron: PaneElectron = {
    WebContentsView: FakeView as never,
    session: { fromPartition: () => ({
      setPermissionRequestHandler: () => {}, setPermissionCheckHandler: () => {},
      webRequest: { onBeforeRequest: (listener) => { before = listener; }, onHeadersReceived: (listener) => { headers = listener; } },
      cookies: { set: async (details) => { cookies.push(details); } },
      clearStorageData: async () => { cleared++; },
    }) },
    host: () => ({ addChildView: (view) => children.add(view as never), removeChildView: (view) => children.delete(view as never) }),
  };
  const ask = <T,>(listener: ((details: T, callback: (response: { cancel?: boolean }) => void) => void) | null, details: T) => new Promise<{ cancel?: boolean }>((resolve) => listener!(details, resolve));
  return { electron, views, children, cookies, before: (url: string) => ask(before, { url }), headers: (details: { url: string; resourceType: string; responseHeaders?: Record<string, string[]> }) => ask(headers, details), cleared: () => cleared };
}

it("places a sandboxed native page over the panel, copies the bot's cookies, follows its front tab and sends followed links to the bot", async () => {
  const fake = fakeElectron();
  const states: unknown[] = [];
  const panes = new NativePanes(async () => fake.electron, (state) => states.push(state));
  let url: string | null = "https://example.com/a";
  const navigated: string[] = [];
  const source: PaneSource = {
    url: () => url,
    cookies: async () => [{ name: "s", value: "1", domain: ".example.com", path: "/", expires: 2_000_000_000, httpOnly: true, secure: true, sameSite: "None" }, { name: "h", value: "2", domain: "example.com", path: "/", expires: -1, httpOnly: false, secure: false, sameSite: "Lax" }],
    egress: new EgressGate(() => ({ allowLocal: false, appPorts: new Set() }), async (host) => host === "example.com" ? ["93.184.216.34"] : ["10.0.0.1"]),
    navigate: (next) => navigated.push(next),
  };
  expect(await panes.place("bot-1", { x: 10.4, y: 20, width: 300, height: 200 }, source)).toEqual({ key: "bot-1", url: "https://example.com/a", refused: null });
  const [view] = fake.views as [typeof fake.views[number]];
  expect(view.options).toMatchObject({ webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, webviewTag: false } });
  expect(view.bounds).toEqual({ x: 10, y: 20, width: 300, height: 200 });
  expect(view.visible).toBe(true);
  expect(view.loads).toEqual(["https://example.com/a"]);
  expect(fake.cookies).toEqual([
    { url: "https://example.com/a", name: "s", value: "1", path: "/", secure: true, httpOnly: true, domain: ".example.com", expirationDate: 2_000_000_000, sameSite: "no_restriction" },
    { url: "https://example.com/a", name: "h", value: "2", path: "/", secure: false, httpOnly: false, sameSite: "lax" },
  ]);
  // Every request passes the bot browser's egress gate.
  expect(await fake.before("https://example.com/x.js")).toEqual({ cancel: false });
  expect(await fake.before("http://router.internal/")).toEqual({ cancel: true });

  // A link followed in the native page is the bot browser's navigation.
  let prevented = false;
  (view.handlers.get("will-navigate") as unknown as (event: { preventDefault(): void }, url: string) => void)({ preventDefault: () => { prevented = true; } }, "https://example.com/b");
  expect(prevented).toBe(true);
  expect(navigated).toEqual(["https://example.com/b"]);
  url = "https://example.com/b";
  await panes.follow("bot-1");
  expect(view.loads.at(-1)).toBe("https://example.com/b");

  // A site that refuses to be framed is not shown, and the panel is told.
  expect(await fake.headers({ url: "https://example.com/b", resourceType: "mainFrame", responseHeaders: { "X-Frame-Options": ["DENY"] } })).toEqual({ cancel: true });
  expect(states.at(-1)).toEqual({ key: "bot-1", url: "https://example.com/b", refused: "https://example.com/b" });
  expect(await fake.headers({ url: "https://cdn.example.com/a.png", resourceType: "image", responseHeaders: { "X-Frame-Options": ["DENY"] } })).toEqual({});

  expect(panes.hide("bot-1")).toMatchObject({ key: "bot-1" });
  expect(view.visible).toBe(false);
  url = "https://example.com/c";
  await panes.follow("bot-1");
  expect(view.loads.at(-1)).toBe("https://example.com/b");
  await panes.close("bot-1");
  expect(view.closed).toBe(true);
  expect(fake.children.size).toBe(0);
  expect(fake.cleared()).toBe(1);
});
