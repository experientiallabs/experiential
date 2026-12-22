import { expect, it, vi } from "vitest";
import { TALK_OPEN_URL, TalkPanel, type TalkWindow } from "./voice-talk-panel.js";

function fakeWindow() {
  const navigate: ((event: { preventDefault(): void }, url: string) => void)[] = [];
  const window = {
    shown: false, bounds: null as unknown, scripts: [] as string[],
    loadURL: vi.fn(async () => {}), showInactive() { this.shown = true; }, hide() { this.shown = false; }, isDestroyed: () => false,
    setBounds(bounds: unknown) { this.bounds = bounds; }, setAlwaysOnTop: () => {},
    webContents: { executeJavaScript: async (code: string) => { window.scripts.push(code); }, on: (_event: string, listener: (typeof navigate)[number]) => { navigate.push(listener); }, setWindowOpenHandler: () => {} },
  };
  return { window, navigate };
}

it("shows at the bottom center without focus, renders text as data, hides after its linger and opens the chat from its link", async () => {
  vi.useFakeTimers();
  const { window, navigate } = fakeWindow();
  const create = vi.fn((_options: Record<string, unknown>) => window as unknown as TalkWindow);
  const opened = vi.fn();
  const panel = new TalkPanel(() => ({ createWindow: create, workArea: () => ({ x: 0, y: 0, width: 1000, height: 800 }) }), opened);
  await panel.show({ name: "Nova", phase: "Listening", open: "Open the chat with Nova", live: true });
  await panel.show({ name: "Nova", phase: "Answered", answer: "</script><b>hi</b>", open: "Open the chat with Nova", live: false }, 1000);
  expect(create).toHaveBeenCalledTimes(1);
  expect(create.mock.calls[0]![0]).toMatchObject({ focusable: false, frame: false, alwaysOnTop: true });
  expect(window.shown).toBe(true);
  expect(window.bounds).toEqual({ x: 290, y: 620, width: 420, height: 132 });
  expect(window.scripts.at(-1)).toBe(`window.render(${JSON.stringify({ name: "Nova", phase: "Answered", answer: "</script><b>hi</b>", open: "Open the chat with Nova", live: false })})`);
  await vi.advanceTimersByTimeAsync(1000);
  expect(window.shown).toBe(false);
  const prevent = vi.fn();
  navigate[0]!({ preventDefault: prevent }, "https://elsewhere.example");
  expect(prevent).toHaveBeenCalled();
  expect(opened).not.toHaveBeenCalled();
  navigate[0]!({ preventDefault: () => {} }, TALK_OPEN_URL);
  expect(opened).toHaveBeenCalledTimes(1);
  vi.useRealTimers();
});
