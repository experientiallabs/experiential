import { StubComputerDriver } from "./stub-driver.js";
import type { NativeHelper } from "../native/helper.js";
import { encodePng } from "./png.js";
import type { CapturedFrame, ComputerDriver, ComputerPermissions, Size } from "./types.js";

/** The menu-bar item while bots use the screen: a short title and its menu. Null removes it. */
export interface IndicatorMenu { title: string; items: { label: string; enabled?: boolean; action?: () => void }[] }

export interface PointerBoxOptions { at: { x: number; y: number }; title: string; placeholder: string; note?: string }
/** What the reply phase shows: a status line, the reply so far, and buttons (label, action name). */
export interface PointerBoxState { status?: string; text?: string; done?: boolean; actions?: [string, string][] }
export interface PointerBox {
  /** The question typed, or null when the box was dismissed. */
  answer: Promise<string | null>;
  update(state: PointerBoxState): void;
  /** A button of the reply phase was pressed (its action name). */
  onAction(listener: (action: string) => void): void;
  close(): void;
}

/** A screen recording in progress: stop() ends it and returns its WebM video and narration. */
export interface ScreenRecording { stop(): Promise<{ video: Buffer; audio: Buffer | null }> }

/** A part of a picture, in its pixels. */
export interface CropRect { x: number; y: number; width: number; height: number }

/** What the computer feature needs from the operating system, injected so it runs in tests without Electron. */
export interface ComputerPlatform {
  driver: ComputerDriver;
  /** Registers the global stop shortcut. False when another app holds it. */
  registerShortcut(accelerator: string, action: () => void): boolean;
  unregisterShortcut(accelerator: string): void;
  /** Keeps the display awake while a bot uses the screen. */
  keepAwake(on: boolean): void;
  openPath(path: string): Promise<void>;
  /** Opens a web address in the user's default browser. */
  openExternal(url: string): Promise<void>;
  /** Restarts the app: macOS applies a new Screen Recording grant only to a fresh process. */
  relaunch(): void;
  /** Cuts a part out of a picture (point and ask sends the part the user meant). */
  crop(frame: CapturedFrame, rect: CropRect): Promise<CapturedFrame>;
  /** Shows (or removes) the menu-bar item. */
  indicator(menu: IndicatorMenu | null): void;
  /** A small floating pill over every app while the screen is recorded (null removes it); its Stop calls `stop`. */
  recordingPill?(since: number | null, stop: () => void): void;
  /** The native helper (macOS), when this build has one: held keys from any app, the pointer, input. */
  helper?: NativeHelper | null;
  /** A small box next to the pointer, over every app: a question, then the reply as it streams. */
  pointerBox(options: PointerBoxOptions): PointerBox;
  /** Brings the app's window forward. */
  focusApp(): void;
  /** Records a display as video (and the microphone for narration) until stopped; absent where it cannot. */
  recordScreen?(options: { displayId?: string; narration: boolean }): Promise<ScreenRecording>;
  /** Marks where a bot just pointed, for a moment, over every app (screen points). */
  showPointer(at: { x: number; y: number }, label: string): void;
}

/** A computer that cannot be driven (Linux, for now): it says so instead of failing later. */
export class UnsupportedDriver implements ComputerDriver {
  readonly kind = "stub" as const;
  async permissions(): Promise<ComputerPermissions> { return { supported: false, screen: "unknown", accessibility: false }; }
  async requestAccess(): Promise<void> {}
  screenSize(): Size { return { width: 0, height: 0 }; }
  private refuse(): never { throw new Error("Computer use works on macOS only."); }
  async capture(): Promise<never> { this.refuse(); }
  async click(): Promise<never> { this.refuse(); }
  async move(): Promise<never> { this.refuse(); }
  async drag(): Promise<never> { this.refuse(); }
  async scroll(): Promise<never> { this.refuse(); }
  async key(): Promise<never> { this.refuse(); }
  async type(): Promise<never> { this.refuse(); }
  async openApp(): Promise<never> { this.refuse(); }
  async openUrl(): Promise<never> { this.refuse(); }
}

/**
 * `EXP_CODE_DESKTOP_COMPUTER=stub` (or `stub-denied`, without the permissions) swaps the real screen
 * for an in-memory one; the end-to-end tests have no display to drive. Anything else is the real Mac.
 */
export function stubDriverFor(env: NodeJS.ProcessEnv): StubComputerDriver | null {
  const value = env.EXP_CODE_DESKTOP_COMPUTER?.trim();
  if (value === "stub") return new StubComputerDriver(true);
  if (value === "stub-denied") return new StubComputerDriver(false);
  return null;
}

/** The platform for tests and CI: a stub screen and no system side effects. */
export function memoryPlatform(driver: ComputerDriver, helper: NativeHelper | null = null): ComputerPlatform & { shortcuts: Map<string, () => void>; menus: (IndicatorMenu | null)[]; pointers: { at: { x: number; y: number }; label: string }[]; answers: (string | null)[]; asked: string[]; boxes: { updates: PointerBoxState[]; press(action: string): void; closed: boolean }[] } {
  const shortcuts = new Map<string, () => void>();
  const answers: (string | null)[] = [];
  const asked: string[] = [];
  const boxes: { updates: PointerBoxState[]; press(action: string): void; closed: boolean }[] = [];
  const menus: (IndicatorMenu | null)[] = [];
  const pointers: { at: { x: number; y: number }; label: string }[] = [];
  return {
    driver, shortcuts, menus, pointers, answers, asked, helper, boxes,
    pointerBox: (options) => {
      asked.push(options.title);
      const listeners: ((action: string) => void)[] = [];
      const box = { updates: [] as PointerBoxState[], closed: false, press: (action: string) => { for (const listener of listeners) listener(action); } };
      boxes.push(box);
      return { answer: Promise.resolve(answers.shift() ?? null), update: (state) => { box.updates.push(state); }, onAction: (listener) => { listeners.push(listener); }, close: () => { box.closed = true; } };
    },
    focusApp: () => {},
    indicator: (menu) => { menus.push(menu); },
    showPointer: (at, label) => { pointers.push({ at, label }); },
    registerShortcut: (accelerator, action) => { shortcuts.set(accelerator, action); return true; },
    unregisterShortcut: (accelerator) => { shortcuts.delete(accelerator); },
    keepAwake: () => {}, openPath: async () => {}, openExternal: async () => {}, relaunch: () => {},
    // The simulated screen has no real pixels to cut: a plain picture of the part's size stands in.
    crop: async (frame, rect) => {
      const width = Math.max(1, Math.round(rect.width)), height = Math.max(1, Math.round(rect.height));
      return { data: encodePng(width, height, new Uint8Array(width * height * 3).fill(200)), mimeType: "image/png", width, height, ...(frame.display ? { display: frame.display } : {}) };
    },
  };
}
