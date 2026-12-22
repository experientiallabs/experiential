/**
 * Where a bot may work with a computer. "mac" is this Mac's own screen; "sandbox" is a local, isolated
 * container; "auto" lets the bot pick one of the two per conversation (computer_select).
 */
export type ComputerPlace = "off" | "auto" | "mac" | "sandbox";
export const COMPUTER_PLACES: readonly ComputerPlace[] = ["off", "auto", "mac", "sandbox"];

/** What macOS reports for the two permissions computer use needs. */
export type ScreenAccess = "granted" | "denied" | "not-determined" | "restricted" | "unknown";
export interface ComputerPermissions {
  /** Whether this platform can drive its own screen at all (macOS only). */
  supported: boolean;
  screen: ScreenAccess;
  accessibility: boolean;
  /** Why this computer cannot be used, when the platform says more than the two permissions. */
  problem?: string;
  /** What the driver itself reported, for the Driver detail disclosure (never sent to a bot). */
  detail?: string;
}
export const permissionsReady = (permissions: ComputerPermissions): boolean =>
  permissions.supported && permissions.screen === "granted" && permissions.accessibility;

export interface Point { x: number; y: number }
export interface Size { width: number; height: number }
export type MouseButton = "left" | "right" | "middle";

/** One display, in global screen points (origin top left of the main display). */
export interface DisplayInfo { id: string; name: string; x: number; y: number; width: number; height: number; primary: boolean }

/** One picture of the screen, scaled down for the model and the panel. `display` is the display it shows. */
export interface CapturedFrame { data: Buffer; mimeType: "image/png" | "image/jpeg"; width: number; height: number; display?: DisplayInfo }

/**
 * Drives one screen. Points are in the screen's own coordinates (macOS points, origin top left of
 * the main display). Every method honors `signal`; nothing runs once it is aborted.
 */
export interface ComputerDriver {
  readonly kind: "mac" | "stub";
  permissions(): Promise<ComputerPermissions>;
  /** Asks macOS for a permission: shows the system prompt where macOS allows it, else opens System Settings. */
  requestAccess(kind: "screen" | "accessibility"): Promise<void>;
  /** The main display's size in points. */
  screenSize(): Size;
  /** Every display, when the driver has several (the main one when it lacks this). */
  displays?(): DisplayInfo[];
  /** A picture of one display (the main one by default). */
  capture(maxWidth: number, format: "png" | "jpeg", signal: AbortSignal, displayId?: string): Promise<CapturedFrame>;
  click(at: Point, button: MouseButton, count: number, signal: AbortSignal): Promise<void>;
  move(to: Point, signal: AbortSignal): Promise<void>;
  drag(from: Point, to: Point, signal: AbortSignal): Promise<void>;
  scroll(at: Point, dx: number, dy: number, signal: AbortSignal): Promise<void>;
  /** A key or a chord such as `cmd+shift+t`, already checked by `parseKeys`. */
  key(keys: ParsedKeys, signal: AbortSignal): Promise<void>;
  type(text: string, signal: AbortSignal): Promise<void>;
  openApp(name: string, signal: AbortSignal): Promise<void>;
  openUrl(url: string, signal: AbortSignal): Promise<void>;
}

export interface ParsedKeys { key: string; code: number; modifiers: ("cmd" | "shift" | "option" | "control")[] }

/** macOS virtual key codes (ANSI layout) for the keys a bot may press. */
export const KEY_CODES: Readonly<Record<string, number>> = {
  a: 0, s: 1, d: 2, f: 3, h: 4, g: 5, z: 6, x: 7, c: 8, v: 9, b: 11, q: 12, w: 13, e: 14, r: 15, y: 16, t: 17,
  "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29, "]": 30,
  o: 31, u: 32, "[": 33, i: 34, p: 35, return: 36, enter: 36, l: 37, j: 38, "'": 39, k: 40, ";": 41, "\\": 42, ",": 43,
  "/": 44, n: 45, m: 46, ".": 47, tab: 48, space: 49, "`": 50, backspace: 51, delete: 51, escape: 53, esc: 53,
  forwarddelete: 117, home: 115, end: 119, pageup: 116, pagedown: 121, left: 123, right: 124, down: 125, up: 126,
  f1: 122, f2: 120, f3: 99, f4: 118, f5: 96, f6: 97, f7: 98, f8: 100, f9: 101, f10: 109, f11: 103, f12: 111,
};
const MODIFIERS: Readonly<Record<string, ParsedKeys["modifiers"][number]>> = {
  cmd: "cmd", command: "cmd", meta: "cmd", shift: "shift", option: "option", alt: "option", opt: "option", ctrl: "control", control: "control",
};

/** Reads `cmd+shift+t`, `Return` or `space`. Throws a message the model can act on. */
export function parseKeys(value: unknown): ParsedKeys {
  if (typeof value !== "string" || !value.trim() || value.length > 64) throw new Error("Give keys like \"return\", \"cmd+c\" or \"cmd+shift+t\".");
  const parts = value.toLowerCase().split("+").map((part) => part.trim()).filter(Boolean);
  const modifiers: ParsedKeys["modifiers"] = [];
  let key: string | null = null;
  for (const part of parts) {
    const modifier = MODIFIERS[part];
    if (modifier) { if (!modifiers.includes(modifier)) modifiers.push(modifier); continue; }
    if (key !== null) throw new Error(`Press one key at a time with its modifiers; "${value}" names two keys.`);
    key = part;
  }
  if (key === null) throw new Error(`"${value}" has no key besides its modifiers.`);
  const code = KEY_CODES[key];
  if (code === undefined) throw new Error(`"${key}" is not a key the computer tools can press. Use computer_type for text.`);
  return { key, code, modifiers };
}

/** The driver's displays, or its one screen as the main display. */
export function displaysOf(driver: ComputerDriver): DisplayInfo[] {
  const listed = driver.displays?.() ?? [];
  if (listed.length) return listed;
  const size = driver.screenSize();
  return [{ id: "main", name: "Screen", x: 0, y: 0, width: size.width, height: size.height, primary: true }];
}
