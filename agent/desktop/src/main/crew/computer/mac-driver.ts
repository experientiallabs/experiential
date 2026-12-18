import { execFile } from "node:child_process";
import type { NativeHelper } from "../native/helper.js";
import type { CapturedFrame, ComputerDriver, DisplayInfo, ComputerPermissions, MouseButton, ParsedKeys, Point, ScreenAccess, Size } from "./types.js";

/** The Electron main-process APIs the macOS driver uses, injected so the driver loads without Electron. */
export interface MacApis {
  desktopCapturer: { getSources(options: { types: ("screen" | "window")[]; thumbnailSize: { width: number; height: number } }): Promise<{ id: string; display_id: string; thumbnail: { isEmpty(): boolean; getSize(): Size; toPNG(): Buffer; toJPEG(quality: number): Buffer } }[]> };
  systemPreferences: { getMediaAccessStatus(kind: "screen"): string; isTrustedAccessibilityClient(prompt: boolean): boolean };
  screen: {
    getPrimaryDisplay(): { id: number; size: Size; bounds?: { x: number; y: number; width: number; height: number }; label?: string };
    getAllDisplays?(): { id: number; size: Size; bounds: { x: number; y: number; width: number; height: number }; label?: string }[];
  };
  clipboard: { readText(): string | Promise<string>; writeText(text: string): void | Promise<void> };
  openExternal(url: string): Promise<void>;
}

/** System Settings panes, opened with the `x-apple.systempreferences` scheme. */
export const SETTINGS_URLS = {
  screen: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
  accessibility: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
} as const;

/**
 * Input goes through macOS's own Quartz event API (`CGEventPost`), reached from the system's
 * `osascript` JavaScript bridge: no bundled binary, and macOS attributes the events to this app,
 * so the Accessibility permission is the app's. One short-lived process per action.
 */
const INPUT_SCRIPT = String.raw`ObjC.import("CoreGraphics");
function post(event) { $.CGEventPost($.kCGHIDEventTap, event); }
function mouse(type, x, y, button) { return $.CGEventCreateMouseEvent(null, type, { x: x, y: y }, button); }
function pause(ms) { delay(ms / 1000); }
function run(argv) {
  const a = JSON.parse(argv[0]);
  const buttons = { left: [$.kCGEventLeftMouseDown, $.kCGEventLeftMouseUp, $.kCGMouseButtonLeft], right: [$.kCGEventRightMouseDown, $.kCGEventRightMouseUp, $.kCGMouseButtonRight], middle: [$.kCGEventOtherMouseDown, $.kCGEventOtherMouseUp, $.kCGMouseButtonCenter] };
  if (a.kind === "move") { post(mouse($.kCGEventMouseMoved, a.x, a.y, $.kCGMouseButtonLeft)); return "ok"; }
  if (a.kind === "click") {
    const b = buttons[a.button];
    post(mouse($.kCGEventMouseMoved, a.x, a.y, b[2])); pause(30);
    for (let i = 1; i <= a.count; i++) {
      const down = mouse(b[0], a.x, a.y, b[2]); $.CGEventSetIntegerValueField(down, $.kCGMouseEventClickState, i); post(down);
      const up = mouse(b[1], a.x, a.y, b[2]); $.CGEventSetIntegerValueField(up, $.kCGMouseEventClickState, i); post(up);
      pause(40);
    }
    return "ok";
  }
  if (a.kind === "drag") {
    post(mouse($.kCGEventMouseMoved, a.x, a.y, $.kCGMouseButtonLeft)); pause(30);
    post(mouse($.kCGEventLeftMouseDown, a.x, a.y, $.kCGMouseButtonLeft));
    for (let i = 1; i <= 12; i++) { pause(16); post(mouse($.kCGEventLeftMouseDragged, a.x + (a.x2 - a.x) * i / 12, a.y + (a.y2 - a.y) * i / 12, $.kCGMouseButtonLeft)); }
    post(mouse($.kCGEventLeftMouseUp, a.x2, a.y2, $.kCGMouseButtonLeft));
    return "ok";
  }
  if (a.kind === "scroll") {
    post(mouse($.kCGEventMouseMoved, a.x, a.y, $.kCGMouseButtonLeft)); pause(30);
    post($.CGEventCreateScrollWheelEvent2(null, $.kCGScrollEventUnitPixel, 2, -a.dy, -a.dx, 0));
    return "ok";
  }
  if (a.kind === "key") {
    const flags = { cmd: $.kCGEventFlagMaskCommand, shift: $.kCGEventFlagMaskShift, option: $.kCGEventFlagMaskAlternate, control: $.kCGEventFlagMaskControl };
    let mask = 0; for (const m of a.modifiers) mask |= flags[m];
    const down = $.CGEventCreateKeyboardEvent(null, a.code, true); $.CGEventSetFlags(down, mask); post(down);
    const up = $.CGEventCreateKeyboardEvent(null, a.code, false); $.CGEventSetFlags(up, mask); post(up);
    return "ok";
  }
  throw new Error("Unknown input action.");
}`;

export function osascript(args: string[], signal: AbortSignal, timeoutMs = 10_000): Promise<string> {
  return new Promise((resolve, reject) => {
    execFile("/usr/bin/osascript", args, { signal, timeout: timeoutMs, maxBuffer: 64 * 1024 }, (error, stdout, stderr) => {
      if (signal.aborted) reject(new Error("Computer action stopped."));
      else if (error) reject(new Error(stderr.trim().split("\n").at(-1) || "macOS refused the input."));
      else resolve(stdout.trim());
    });
  });
}
export function openCommand(args: string[], signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    execFile("/usr/bin/open", args, { signal, timeout: 15_000 }, (error) => {
      if (signal.aborted) reject(new Error("Computer action stopped."));
      else if (error) reject(new Error(args[0] === "-a" ? `macOS could not find an app named "${args[1]}".` : "macOS could not open that address."));
      else resolve();
    });
  });
}
const pauseMs = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** This Mac's main display, driven with the user's Screen Recording and Accessibility permissions. */
export class MacComputerDriver implements ComputerDriver {
  readonly kind = "mac" as const;
  constructor(private readonly apis: MacApis, private readonly script: (args: string[], signal: AbortSignal) => Promise<string> = osascript,
    private readonly open: (args: string[], signal: AbortSignal) => Promise<void> = openCommand,
    /** The native helper, when this build has one: faster input and typing without the clipboard. */
    private readonly helper: NativeHelper | null = null) {}

  /** Whether input goes through the native helper (its watchdog restarts it), else through osascript. */
  private get native(): boolean {
    const status = this.helper?.status.status;
    return status === "running" || status === "starting" || status === "restarting" || status === "stopped" && this.helper?.status.problem === null;
  }

  async permissions(): Promise<ComputerPermissions> {
    const status = this.apis.systemPreferences.getMediaAccessStatus("screen");
    const screen: ScreenAccess = ["granted", "denied", "not-determined", "restricted"].includes(status) ? status as ScreenAccess : "unknown";
    return { supported: true, screen, accessibility: this.apis.systemPreferences.isTrustedAccessibilityClient(false) };
  }
  async requestAccess(kind: "screen" | "accessibility"): Promise<void> {
    if (kind === "accessibility") {
      // Shows macOS's own prompt the first time; afterwards only System Settings can grant it.
      if (!this.apis.systemPreferences.isTrustedAccessibilityClient(true)) await this.apis.openExternal(SETTINGS_URLS.accessibility);
      return;
    }
    if (this.apis.systemPreferences.getMediaAccessStatus("screen") === "not-determined") {
      // Asking for a capture is what makes macOS show its Screen Recording prompt.
      await this.apis.desktopCapturer.getSources({ types: ["screen"], thumbnailSize: { width: 1, height: 1 } }).catch(() => []);
      return;
    }
    await this.apis.openExternal(SETTINGS_URLS.screen);
  }
  screenSize(): Size { return this.apis.screen.getPrimaryDisplay().size; }
  displays(): DisplayInfo[] {
    const primary = this.apis.screen.getPrimaryDisplay();
    const all = this.apis.screen.getAllDisplays?.() ?? [{ ...primary, bounds: primary.bounds ?? { x: 0, y: 0, ...primary.size } }];
    return all.map((display, index) => ({ id: String(display.id), name: display.label || `Display ${index + 1}`, ...display.bounds, primary: display.id === primary.id }));
  }
  async capture(maxWidth: number, format: "png" | "jpeg", signal: AbortSignal, displayId?: string): Promise<CapturedFrame> {
    signal.throwIfAborted();
    const displays = this.displays();
    const display = displays.find((entry) => entry.id === displayId) ?? displays.find((entry) => entry.primary) ?? displays[0]!;
    const width = Math.min(maxWidth, display.width);
    const height = Math.round(width * display.height / display.width);
    const sources = await this.apis.desktopCapturer.getSources({ types: ["screen"], thumbnailSize: { width, height } });
    signal.throwIfAborted();
    const source = sources.find((entry) => entry.display_id === display.id) ?? (display.primary ? sources[0] : undefined);
    // Without Screen Recording, macOS returns an empty picture (or only the desktop) instead of an error.
    if (!source || source.thumbnail.isEmpty()) throw new Error("macOS returned no picture of the screen. Check Screen Recording in System Settings.");
    const size = source.thumbnail.getSize();
    const data = format === "png" ? source.thumbnail.toPNG() : source.thumbnail.toJPEG(72);
    return { data, mimeType: format === "png" ? "image/png" : "image/jpeg", ...size, display };
  }
  private async input(action: Record<string, unknown>, signal: AbortSignal): Promise<string> {
    signal.throwIfAborted();
    if (this.helper && this.native) { await this.helper.input(action); signal.throwIfAborted(); return "ok"; }
    return this.script(["-l", "JavaScript", "-e", INPUT_SCRIPT, JSON.stringify(action)], signal);
  }
  async click(at: Point, button: MouseButton, count: number, signal: AbortSignal) {
    // A plain click on a control goes through accessibility first: the user's pointer stays where it is.
    if (this.helper && this.native && button === "left" && count === 1) {
      const pressed = await this.helper.press(at.x, at.y).catch(() => false);
      signal.throwIfAborted();
      if (pressed) return;
    }
    await this.input({ kind: "click", x: at.x, y: at.y, button, count }, signal);
  }
  async move(to: Point, signal: AbortSignal) { await this.input({ kind: "move", x: to.x, y: to.y }, signal); }
  async drag(from: Point, to: Point, signal: AbortSignal) { await this.input({ kind: "drag", x: from.x, y: from.y, x2: to.x, y2: to.y }, signal); }
  async scroll(at: Point, dx: number, dy: number, signal: AbortSignal) { await this.input({ kind: "scroll", x: at.x, y: at.y, dx: Math.round(dx), dy: Math.round(dy) }, signal); }
  async key(keys: ParsedKeys, signal: AbortSignal) { await this.input({ kind: "key", code: keys.code, modifiers: keys.modifiers }, signal); }
  /**
   * Types by pasting: the text goes through the clipboard and Command-V, which reaches every app
   * and any script. The user's clipboard text is put back afterwards.
   */
  async type(text: string, signal: AbortSignal) {
    if (this.helper && this.native) { await this.input({ kind: "type", text }, signal); return; }
    const previous = await this.apis.clipboard.readText();
    await this.apis.clipboard.writeText(text);
    try {
      await this.input({ kind: "key", code: 9, modifiers: ["cmd"] }, signal);
      await pauseMs(250);
    } finally { await this.apis.clipboard.writeText(previous); }
  }
  async openApp(name: string, signal: AbortSignal) { await this.open(["-a", name], signal); }
  async openUrl(url: string, signal: AbortSignal) { await this.open([url], signal); }
}
