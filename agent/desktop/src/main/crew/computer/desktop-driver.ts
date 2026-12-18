import { DESKTOP_SCREEN } from "./desktop-image.js";
import { DESKTOP_SESSION, type DesktopHost } from "./desktop-host.js";
import type { CapturedFrame, ComputerDriver, ComputerPermissions, MouseButton, ParsedKeys, Point, Size } from "./types.js";

/** X keysyms for the keys `parseKeys` accepts that are not themselves a letter or digit. */
const KEYSYMS: Readonly<Record<string, string>> = {
  return: "Return", enter: "Return", tab: "Tab", space: "space", backspace: "BackSpace", delete: "BackSpace", forwarddelete: "Delete",
  escape: "Escape", esc: "Escape", home: "Home", end: "End", pageup: "Prior", pagedown: "Next", left: "Left", right: "Right", up: "Up", down: "Down",
  "=": "equal", "-": "minus", "[": "bracketleft", "]": "bracketright", "'": "apostrophe", ";": "semicolon", "\\": "backslash", ",": "comma",
  "/": "slash", ".": "period", "`": "grave",
};
/** A bot thinks in Mac chords; on the Linux desktop Command is Control (cmd+c copies). */
const MODIFIER_KEYSYMS = { cmd: "ctrl", control: "ctrl", option: "alt", shift: "shift" } as const;
const BUTTONS: Record<MouseButton, string> = { left: "1", middle: "2", right: "3" };
/** Apps a bot may open by name: the browser and the terminal, under a few names each. */
const APPS: Readonly<Record<string, string>> = {
  browser: "browser", chromium: "browser", chrome: "browser", "google chrome": "browser", firefox: "browser", safari: "browser", "web browser": "browser",
  terminal: "xterm", xterm: "xterm", shell: "xterm", console: "xterm",
};

/** The xdotool chord for parsed keys, such as `ctrl+shift+t`. */
export function xdotoolKeys(keys: ParsedKeys): string {
  const key = KEYSYMS[keys.key] ?? (/^f\d{1,2}$/.test(keys.key) ? keys.key.toUpperCase() : keys.key);
  return [...new Set<string>(keys.modifiers.map((modifier) => MODIFIER_KEYSYMS[modifier])), key].join("+");
}

export interface SandboxDesktopDriverDeps {
  host: DesktopHost;
  /** The container this driver acts in (it follows the isolation setting). */
  container: () => string;
  /** Starts a stopped desktop and waits until it answers; throws a message for the model when it cannot. */
  ensureReady: (signal: AbortSignal) => Promise<void>;
  /** Marks the desktop as used now (the idle stop counts from the last use). */
  touch?: () => void;
}

/**
 * Drives a bot's private desktop: input through xdotool and pictures of the X display, both run in
 * the container with `exec`. Coordinates are the desktop's own pixels.
 */
export class SandboxDesktopDriver implements ComputerDriver {
  readonly kind = "stub" as const;
  constructor(private readonly deps: SandboxDesktopDriverDeps) {}

  /** Granted once the desktop runs (a stopped one is started); otherwise the error says what to do. */
  async permissions(): Promise<ComputerPermissions> {
    await this.deps.ensureReady(AbortSignal.timeout(90_000));
    return { supported: true, screen: "granted", accessibility: true };
  }
  async requestAccess(): Promise<void> {}
  screenSize(): Size { return { ...DESKTOP_SCREEN }; }

  private async run(command: string[], signal: AbortSignal, detach = false): Promise<string> {
    signal.throwIfAborted();
    this.deps.touch?.();
    const result = await this.deps.host.exec(this.deps.container(), command, { ...DESKTOP_SESSION, detach, timeoutMs: 30_000, signal });
    if (result.code !== 0) throw new Error(`The private desktop did not do that: ${result.stderr.trim().split("\n").at(-1) || `exit code ${result.code}`}`);
    return result.stdout;
  }

  async capture(maxWidth: number, format: "png" | "jpeg", signal: AbortSignal): Promise<CapturedFrame> {
    const width = Math.max(64, Math.min(DESKTOP_SCREEN.width, Math.round(maxWidth)));
    const height = Math.round(width * DESKTOP_SCREEN.height / DESKTOP_SCREEN.width);
    const output = format === "jpeg" ? "-quality 80 jpeg:-" : "png:-";
    const base64 = await this.run(["sh", "-c", `import -window root -resize ${width}x${height}! ${output} | base64 -w0`], signal);
    const data = Buffer.from(base64.trim(), "base64");
    if (!data.length) throw new Error("The private desktop sent an empty picture.");
    return { data, mimeType: format === "jpeg" ? "image/jpeg" : "image/png", width, height };
  }
  private at(point: Point): string[] {
    const x = Math.max(0, Math.min(DESKTOP_SCREEN.width - 1, Math.round(point.x)));
    const y = Math.max(0, Math.min(DESKTOP_SCREEN.height - 1, Math.round(point.y)));
    return [String(x), String(y)];
  }
  async click(at: Point, button: MouseButton, count: number, signal: AbortSignal): Promise<void> {
    await this.run(["xdotool", "mousemove", ...this.at(at), "click", "--repeat", String(Math.max(1, Math.min(3, count))), "--delay", "80", BUTTONS[button]], signal);
  }
  async move(to: Point, signal: AbortSignal): Promise<void> {
    await this.run(["xdotool", "mousemove", ...this.at(to)], signal);
  }
  async drag(from: Point, to: Point, signal: AbortSignal): Promise<void> {
    await this.run(["xdotool", "mousemove", ...this.at(from), "mousedown", "1", "mousemove", "--sync", ...this.at(to), "mouseup", "1"], signal);
  }
  async scroll(at: Point, dx: number, dy: number, signal: AbortSignal): Promise<void> {
    // One wheel click is about 40 pixels.
    const steps = (pixels: number) => Math.min(50, Math.max(1, Math.round(Math.abs(pixels) / 40)));
    const command = ["xdotool", "mousemove", ...this.at(at)];
    if (dy) command.push("click", "--repeat", String(steps(dy)), dy > 0 ? "5" : "4");
    if (dx) command.push("click", "--repeat", String(steps(dx)), dx > 0 ? "7" : "6");
    await this.run(command, signal);
  }
  async key(keys: ParsedKeys, signal: AbortSignal): Promise<void> {
    await this.run(["xdotool", "key", "--clearmodifiers", xdotoolKeys(keys)], signal);
  }
  async type(text: string, signal: AbortSignal): Promise<void> {
    await this.run(["xdotool", "type", "--delay", "12", "--", text], signal);
  }
  async openApp(name: string, signal: AbortSignal): Promise<void> {
    const program = APPS[name.trim().toLowerCase()];
    if (!program) throw new Error(`The private desktop has a web browser and a terminal; "${name}" is not installed. Install apps with sandbox_exec.`);
    await this.run([program], signal, true);
  }
  async openUrl(url: string, signal: AbortSignal): Promise<void> {
    let parsed: URL;
    try { parsed = new URL(url); } catch { throw new Error("Give a full web address, such as https://example.com."); }
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") throw new Error("Only web addresses (http or https) open in the private desktop.");
    await this.run(["browser", parsed.href], signal, true);
  }
}
