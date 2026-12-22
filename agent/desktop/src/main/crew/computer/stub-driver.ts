import { existsSync } from "node:fs";
import { encodePng } from "./png.js";
import type { CapturedFrame, ComputerDriver, DisplayInfo, ComputerPermissions, MouseButton, ParsedKeys, Point, Size } from "./types.js";

/** One action the stub performed, for tests to read back. */
export type StubAction =
  | { kind: "click"; at: Point; button: MouseButton; count: number }
  | { kind: "move"; to: Point }
  | { kind: "drag"; from: Point; to: Point }
  | { kind: "scroll"; at: Point; dx: number; dy: number }
  | { kind: "key"; keys: string }
  | { kind: "type"; text: string }
  | { kind: "open-app"; name: string }
  | { kind: "open-url"; url: string };

const SCREEN: Size = { width: 1440, height: 900 };
/** Two displays side by side: the main one, and a larger one to its right. */
export const STUB_DISPLAYS: DisplayInfo[] = [
  { id: "1", name: "Built-in display", x: 0, y: 0, ...SCREEN, primary: true },
  { id: "2", name: "Studio display", x: 1440, y: 0, width: 1920, height: 1080, primary: false },
];
const wait = (ms: number, signal: AbortSignal) => new Promise<void>((resolve, reject) => {
  if (signal.aborted) { reject(signal.reason); return; }
  const timer = setTimeout(() => { signal.removeEventListener("abort", stop); resolve(); }, ms);
  const stop = () => { clearTimeout(timer); reject(signal.reason); };
  signal.addEventListener("abort", stop, { once: true });
});

/**
 * A screen that exists only in memory: CI and the end-to-end tests have no display to drive. It
 * draws a plain desktop that changes with each action and marks the last pointer position.
 * `EXP_CODE_DESKTOP_COMPUTER=stub` selects it; `stub-denied` reports both permissions missing.
 */
export class StubComputerDriver implements ComputerDriver {
  readonly kind = "stub" as const;
  readonly actions: StubAction[] = [];
  private pointer: Point = { x: SCREEN.width / 2, y: SCREEN.height / 2 };
  constructor(private granted = true, private actionDelayMs = 0) {}

  async permissions(): Promise<ComputerPermissions> {
    // A test grants access "in System Settings" by creating the file EXP_STUB_COMPUTER_GRANT names.
    const grant = process.env.EXP_STUB_COMPUTER_GRANT;
    if (!this.granted && grant && existsSync(grant)) this.granted = true;
    return this.granted ? { supported: true, screen: "granted", accessibility: true }
      : { supported: true, screen: "denied", accessibility: false, detail: "The simulated screen reports that Screen Recording and Accessibility were not granted." };
  }
  async requestAccess(): Promise<void> {}
  screenSize(): Size { return SCREEN; }
  displays(): DisplayInfo[] { return STUB_DISPLAYS.map((display) => ({ ...display })); }
  async capture(maxWidth: number, _format: "png" | "jpeg", signal: AbortSignal, displayId?: string): Promise<CapturedFrame> {
    signal.throwIfAborted();
    const display = STUB_DISPLAYS.find((entry) => entry.id === displayId) ?? STUB_DISPLAYS[0]!;
    const width = Math.min(maxWidth, 480);
    const height = Math.round(width * display.height / display.width);
    const shade = (this.actions.length * 37) % 80;
    const pixels = new Uint8Array(width * height * 3);
    const px = Math.round((this.pointer.x - display.x) * width / display.width);
    const py = Math.round((this.pointer.y - display.y) * height / display.height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 3;
        const bar = y < 14;
        const near = Math.abs(x - px) <= 4 && Math.abs(y - py) <= 4;
        pixels[i] = near ? 22 : bar ? 236 : (display.primary ? 40 : 90) + shade;
        pixels[i + 1] = near ? 138 : bar ? 236 : 70 + shade;
        pixels[i + 2] = near ? 73 : bar ? 236 : 120 + shade;
      }
    }
    return { data: encodePng(width, height, pixels), mimeType: "image/png", width, height, display: { ...display } };
  }
  private async act(action: StubAction, signal: AbortSignal): Promise<void> {
    signal.throwIfAborted();
    if (this.actionDelayMs) await wait(this.actionDelayMs, signal);
    this.actions.push(action);
  }
  click(at: Point, button: MouseButton, count: number, signal: AbortSignal) { this.pointer = at; return this.act({ kind: "click", at, button, count }, signal); }
  move(to: Point, signal: AbortSignal) { this.pointer = to; return this.act({ kind: "move", to }, signal); }
  drag(from: Point, to: Point, signal: AbortSignal) { this.pointer = to; return this.act({ kind: "drag", from, to }, signal); }
  scroll(at: Point, dx: number, dy: number, signal: AbortSignal) { return this.act({ kind: "scroll", at, dx, dy }, signal); }
  key(keys: ParsedKeys, signal: AbortSignal) { return this.act({ kind: "key", keys: [...keys.modifiers, keys.key].join("+") }, signal); }
  type(text: string, signal: AbortSignal) { return this.act({ kind: "type", text }, signal); }
  openApp(name: string, signal: AbortSignal) { return this.act({ kind: "open-app", name }, signal); }
  openUrl(url: string, signal: AbortSignal) { return this.act({ kind: "open-url", url }, signal); }
}
