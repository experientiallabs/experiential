import { StubComputerDriver } from "./stub-driver.js";
import { encodePng } from "./png.js";
import type { CapturedFrame, ComputerDriver, ComputerPermissions, Size } from "./types.js";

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
  /** Restarts the app: macOS applies a new Screen Recording grant only to a fresh process. */
  relaunch(): void;
  /** Cuts a part out of a picture (point and ask sends the part the user meant). */
  crop(frame: CapturedFrame, rect: CropRect): Promise<CapturedFrame>;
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
export function memoryPlatform(driver: ComputerDriver): ComputerPlatform & { shortcuts: Map<string, () => void> } {
  const shortcuts = new Map<string, () => void>();
  return {
    driver, shortcuts,
    registerShortcut: (accelerator, action) => { shortcuts.set(accelerator, action); return true; },
    unregisterShortcut: (accelerator) => { shortcuts.delete(accelerator); },
    keepAwake: () => {}, openPath: async () => {}, relaunch: () => {},
    // The simulated screen has no real pixels to cut: a plain picture of the part's size stands in.
    crop: async (frame, rect) => {
      const width = Math.max(1, Math.round(rect.width)), height = Math.max(1, Math.round(rect.height));
      return { data: encodePng(width, height, new Uint8Array(width * height * 3).fill(200)), mimeType: "image/png", width, height, ...(frame.display ? { display: frame.display } : {}) };
    },
  };
}
