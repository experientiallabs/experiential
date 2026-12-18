import { expect, it } from "vitest";
import type { PanelState } from "./api.js";
import { parsePipAction, PIP_FRAME, PIP_STATE, pipPageUrl, pipView, PipWindows, type PipAction, type PipElectron } from "./pip.js";

function fakeElectron() {
  const windows: FakeWindow[] = [];
  let listener: ((sender: number, message: unknown) => void) | null = null;
  const permissions: boolean[] = [];
  let next = 1;
  class FakeWindow {
    readonly sent: [string, unknown][] = [];
    readonly handlers = new Map<string, (...args: unknown[]) => void>();
    destroyed = false;
    url = "";
    level: string | undefined;
    readonly webContents = {
      id: next++,
      send: (channel: string, payload: unknown) => { this.sent.push([channel, payload]); },
      on: (event: string, handler: (...args: unknown[]) => void) => { this.handlers.set(event, handler); },
      setWindowOpenHandler: (handler: () => { action: "deny" }) => { this.handlers.set("open", handler as never); },
    };
    constructor(readonly options: Record<string, unknown>) { windows.push(this); }
    async loadURL(url: string) { this.url = url; }
    on(event: string, handler: () => void) { this.handlers.set(event, handler); }
    setAlwaysOnTop(_flag: boolean, level?: string) { this.level = level; }
    focus() {}
    close() { this.destroyed = true; this.handlers.get("closed")?.(); }
    isDestroyed() { return this.destroyed; }
  }
  const electron: PipElectron = {
    BrowserWindow: FakeWindow as never,
    session: { fromPartition: () => ({
      setPermissionRequestHandler: (handler) => handler(null, "camera", (granted) => permissions.push(granted)),
      setPermissionCheckHandler: (handler) => permissions.push(handler()),
    }) },
    listen: (handler) => { listener = handler; },
    preload: "/app/browser-pip-preload.cjs",
  };
  return { electron, windows, permissions, message: (sender: number, message: unknown) => listener?.(sender, message) };
}

const running = { key: "bot-1", status: "running", control: { state: "idle" } } as PanelState;

it("opens one locked, frameless, always-on-top window per bot, relays frames and state, and takes only checked actions", async () => {
  const fake = fakeElectron();
  const acted: [string, PipAction][] = [];
  const changes: string[][] = [];
  const pips = new PipWindows(async () => fake.electron, { act: async (botId, action) => { acted.push([botId, action]); }, changed: (bots) => changes.push(bots) });
  expect(await pips.show("b1", "bot-1", "Nova's browser", running)).toBe(true);
  expect(await pips.show("b1", "bot-1", "Nova's browser", running)).toBe(false);
  const [window] = fake.windows as [typeof fake.windows[number]];
  expect(window.options).toMatchObject({ frame: false, alwaysOnTop: true, movable: true, webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false, preload: "/app/browser-pip-preload.cjs", webviewTag: false } });
  expect(window.level).toBe("floating");
  expect(window.url).toBe(pipPageUrl());
  expect(fake.permissions.every((granted) => !granted)).toBe(true);
  let prevented = false;
  (window.handlers.get("will-navigate") as (event: { preventDefault(): void }, url: string) => void)({ preventDefault: () => { prevented = true; } }, "https://example.com");
  expect(prevented).toBe(true);
  expect(window.sent[0]).toEqual([PIP_STATE, { title: "Nova's browser", status: "Watching", holds: false, canTake: true }]);

  pips.frame({ key: "bot-1", data: "AAA", width: 10, height: 5, at: 1 });
  pips.frame({ key: "bot-2", data: "BBB", width: 10, height: 5, at: 1 });
  expect(window.sent.filter(([channel]) => channel === PIP_FRAME)).toEqual([[PIP_FRAME, { key: "bot-1", data: "AAA", width: 10, height: 5, at: 1 }]]);
  pips.state({ ...running, control: { state: "user", kept: true } });
  expect(window.sent.at(-1)).toEqual([PIP_STATE, expect.objectContaining({ status: "You're using the browser", holds: true })]);

  fake.message(window.webContents.id, { type: "take" });
  fake.message(window.webContents.id, { type: "input", event: { type: "down", x: 3, y: 4, button: "left", clicks: 9 } });
  fake.message(window.webContents.id, { type: "evaluate", code: "x" });
  fake.message(999, { type: "take" });
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(acted).toEqual([["b1", { type: "take" }], ["b1", { type: "input", event: { type: "down", x: 3, y: 4, button: "left", clicks: 3 } }]]);

  // Closing the window (its X or the system's) tells the feature so the screencast stops.
  window.close();
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(pips.bots()).toEqual([]);
  expect(acted.at(-1)).toEqual(["b1", { type: "close" }]);
  expect(changes).toEqual([["b1"], []]);
});

it("checks the actions a floating window may send", () => {
  expect(parsePipAction({ type: "handBack" })).toEqual({ type: "handBack" });
  expect(parsePipAction({ type: "input", event: { type: "keydown", key: "a".repeat(33) } })).toBeNull();
  expect(parsePipAction({ type: "input", event: { type: "wheel", x: 1, y: 2, dx: 0, dy: 10 } })).toEqual({ type: "input", event: { type: "wheel", x: 1, y: 2, dx: 0, dy: 10 } });
  expect(parsePipAction({ type: "input", event: { type: "move", x: Number.NaN, y: 1 } })).toBeNull();
  expect(parsePipAction({ type: "input", event: { type: "text", text: "x" } })).toBeNull();
  expect(parsePipAction("take")).toBeNull();
  expect(pipView("T", null)).toEqual({ title: "T", status: "Starting...", holds: false, canTake: false });
  expect(pipView("T", { ...running, control: { state: "bot", botName: "Nova" } }).status).toBe("Nova has control");
});
