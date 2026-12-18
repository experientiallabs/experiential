import { expect, it, vi } from "vitest";
import { MacComputerDriver, SETTINGS_URLS, type MacApis } from "./mac-driver.js";

function apis(overrides: Partial<{ screen: string; trusted: boolean; empty: boolean }> = {}) {
  let clipboard = "the user's clipboard";
  const thumbnail = { isEmpty: () => overrides.empty === true, getSize: () => ({ width: 1280, height: 800 }), toPNG: () => Buffer.from("png"), toJPEG: () => Buffer.from("jpeg") };
  const value = {
    desktopCapturer: { getSources: vi.fn(async () => [{ id: "screen:2", display_id: "2", thumbnail }, { id: "screen:1", display_id: "1", thumbnail }]) },
    systemPreferences: { getMediaAccessStatus: vi.fn(() => overrides.screen ?? "granted"), isTrustedAccessibilityClient: vi.fn(() => overrides.trusted ?? true) },
    screen: { getPrimaryDisplay: () => ({ id: 1, size: { width: 1512, height: 945 } }) },
    clipboard: { readText: () => clipboard, writeText: (text: string) => { clipboard = text; } },
    openExternal: vi.fn(async (_url: string) => {}),
  } satisfies MacApis;
  return { value, clipboard: () => clipboard };
}

it("reads both permissions and fails closed on an unknown screen status", async () => {
  expect(await new MacComputerDriver(apis().value).permissions()).toEqual({ supported: true, screen: "granted", accessibility: true });
  expect(await new MacComputerDriver(apis({ screen: "weird", trusted: false }).value).permissions()).toEqual({ supported: true, screen: "unknown", accessibility: false });
});

it("asks macOS for a permission, else opens the right System Settings pane", async () => {
  const denied = apis({ screen: "denied", trusted: false });
  const driver = new MacComputerDriver(denied.value);
  await driver.requestAccess("screen");
  await driver.requestAccess("accessibility");
  expect(denied.value.openExternal.mock.calls.map(([url]) => url)).toEqual([SETTINGS_URLS.screen, SETTINGS_URLS.accessibility]);
  expect(denied.value.systemPreferences.isTrustedAccessibilityClient).toHaveBeenCalledWith(true);
  const fresh = apis({ screen: "not-determined" });
  await new MacComputerDriver(fresh.value).requestAccess("screen");
  expect(fresh.value.desktopCapturer.getSources).toHaveBeenCalled();
  expect(fresh.value.openExternal).not.toHaveBeenCalled();
});

it("captures the main display at the asked width, and refuses an empty picture", async () => {
  const mac = apis();
  const frame = await new MacComputerDriver(mac.value).capture(1280, "jpeg", new AbortController().signal);
  expect(frame).toEqual({ data: Buffer.from("jpeg"), mimeType: "image/jpeg", width: 1280, height: 800, display: { id: "1", name: "Display 1", x: 0, y: 0, width: 1512, height: 945, primary: true } });
  expect(mac.value.desktopCapturer.getSources).toHaveBeenCalledWith({ types: ["screen"], thumbnailSize: { width: 1280, height: 800 } });
  await expect(new MacComputerDriver(apis({ empty: true }).value).capture(1280, "png", new AbortController().signal)).rejects.toThrow(/Screen Recording/);
});

it("sends input as Quartz events through osascript, and types by pasting with the clipboard put back", async () => {
  const mac = apis();
  const script = vi.fn(async (_args: string[], _signal: AbortSignal) => "ok");
  const open = vi.fn(async (_args: string[], _signal: AbortSignal) => {});
  const driver = new MacComputerDriver(mac.value, script, open);
  const signal = new AbortController().signal;
  await driver.click({ x: 10, y: 20 }, "right", 2, signal);
  await driver.key({ key: "t", code: 17, modifiers: ["cmd", "shift"] }, signal);
  await driver.type("hello", signal);
  const actions = script.mock.calls.map(([args]) => JSON.parse(args.at(-1)!));
  expect(script.mock.calls[0]![0].slice(0, 3)).toEqual(["-l", "JavaScript", "-e"]);
  expect(actions).toEqual([
    { kind: "click", x: 10, y: 20, button: "right", count: 2 },
    { kind: "key", code: 17, modifiers: ["cmd", "shift"] },
    { kind: "key", code: 9, modifiers: ["cmd"] },
  ]);
  expect(mac.clipboard()).toBe("the user's clipboard");
  await driver.openApp("Notes", signal);
  await driver.openUrl("https://example.com/", signal);
  expect(open.mock.calls.map(([args]) => args)).toEqual([["-a", "Notes"], ["https://example.com/"]]);
});

it("sends input through the native helper when the build has one, typing without the clipboard", async () => {
  const mac = apis();
  const sent: Record<string, unknown>[] = [];
  const helper = { status: { status: "running", restarts: 0, problem: null }, press: vi.fn(async () => false), input: vi.fn(async (action: Record<string, unknown>) => { sent.push(action); }) };
  const script = vi.fn(async () => "ok");
  const driver = new MacComputerDriver(mac.value, script, async () => {}, helper as never);
  await driver.type("héllo", new AbortController().signal);
  await driver.click({ x: 3, y: 4 }, "left", 1, new AbortController().signal);
  expect(sent).toEqual([{ kind: "type", text: "héllo" }, { kind: "click", x: 3, y: 4, button: "left", count: 1 }]);
  expect(script).not.toHaveBeenCalled();
  expect(mac.clipboard()).toBe("the user's clipboard");
});

it("lists every display and captures the one asked for", async () => {
  const mac = apis();
  const value = { ...mac.value, screen: { ...mac.value.screen,
    getAllDisplays: () => [{ id: 1, label: "Built-in", size: { width: 1512, height: 945 }, bounds: { x: 0, y: 0, width: 1512, height: 945 } },
      { id: 2, label: "Studio", size: { width: 2560, height: 1440 }, bounds: { x: 1512, y: -200, width: 2560, height: 1440 } }] } };
  const driver = new MacComputerDriver(value);
  expect(driver.displays().map((display) => [display.id, display.name, display.x, display.primary])).toEqual([["1", "Built-in", 0, true], ["2", "Studio", 1512, false]]);
  const frame = await driver.capture(1280, "png", new AbortController().signal, "2");
  expect(frame.display).toMatchObject({ id: "2", y: -200 });
  expect(value.desktopCapturer.getSources).toHaveBeenLastCalledWith({ types: ["screen"], thumbnailSize: { width: 1280, height: 720 } });
});

it("presses a control through accessibility first, so the pointer stays put", async () => {
  const helper = { status: { status: "running", restarts: 0, problem: null }, press: vi.fn(async () => true), input: vi.fn(async () => {}) };
  const driver = new MacComputerDriver(apis().value, vi.fn(async () => "ok"), async () => {}, helper as never);
  await driver.click({ x: 3, y: 4 }, "left", 1, new AbortController().signal);
  expect(helper.press).toHaveBeenCalledWith(3, 4);
  expect(helper.input).not.toHaveBeenCalled();
  await driver.click({ x: 3, y: 4 }, "left", 2, new AbortController().signal);
  expect(helper.input).toHaveBeenCalledTimes(1);
});
