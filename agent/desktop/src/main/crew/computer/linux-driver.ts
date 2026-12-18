import { access, constants } from "node:fs/promises";
import { delimiter, join } from "node:path";
import { xdotoolKeys } from "./desktop-driver.js";
import type { MacApis } from "./mac-driver.js";
import type { Exec } from "./sandbox.js";
import type { CapturedFrame, ComputerDriver, ComputerPermissions, DisplayInfo, MouseButton, ParsedKeys, Point, Size } from "./types.js";

const BUTTONS: Record<MouseButton, string> = { left: "1", middle: "2", right: "3" };
const steps = (pixels: number) => Math.max(1, Math.min(30, Math.round(Math.abs(pixels) / 40)));

/**
 * This computer on Linux: an X11 session, driven with xdotool (installed by the user from their
 * distribution) and captured with Electron's desktopCapturer. Fails closed on Wayland, which lets
 * no app drive or capture other windows this way, and when xdotool is missing.
 */
export class LinuxComputerDriver implements ComputerDriver {
  readonly kind = "mac" as const;
  private xdotool: Promise<string | null> | null = null;
  constructor(private readonly apis: Pick<MacApis, "desktopCapturer" | "screen" | "openExternal">, private readonly exec: Exec, private readonly env: NodeJS.ProcessEnv = process.env) {}

  private findXdotool(): Promise<string | null> {
    return this.xdotool ??= (async () => {
      for (const folder of [...(this.env.PATH ?? "").split(delimiter).filter(Boolean), "/usr/bin", "/usr/local/bin"]) {
        try { await access(join(folder, "xdotool"), constants.X_OK); return join(folder, "xdotool"); } catch { /* next folder */ }
      }
      return null;
    })();
  }
  async permissions(): Promise<ComputerPermissions> {
    if (this.env.XDG_SESSION_TYPE === "wayland" || this.env.WAYLAND_DISPLAY && !this.env.DISPLAY) {
      return { supported: false, screen: "denied", accessibility: false, problem: "This session uses Wayland, which lets no app use other apps' windows. Sign in with an X11 (Xorg) session to use this computer." };
    }
    if (!this.env.DISPLAY) return { supported: false, screen: "unknown", accessibility: false, problem: "No X11 display is available." };
    const tool = await this.findXdotool();
    return { supported: true, screen: "granted", accessibility: tool !== null, ...(tool ? {} : { problem: "Install xdotool from your distribution (for example: sudo apt install xdotool) so bots can click and type." }) };
  }
  async requestAccess(): Promise<void> { this.xdotool = null; }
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
    const source = sources.find((entry) => entry.display_id === display.id) ?? (display.primary ? sources[0] : undefined);
    if (!source || source.thumbnail.isEmpty()) throw new Error("The desktop returned no picture of the screen.");
    const size = source.thumbnail.getSize();
    return { data: format === "png" ? source.thumbnail.toPNG() : source.thumbnail.toJPEG(72), mimeType: format === "png" ? "image/png" : "image/jpeg", ...size, display };
  }
  private async run(args: string[], signal: AbortSignal): Promise<void> {
    const tool = await this.findXdotool();
    if (!tool) throw new Error("Install xdotool so bots can click and type on this computer.");
    const result = await this.exec(tool, args, { signal, timeoutMs: 15_000 });
    if (result.code !== 0) throw new Error(result.stderr.trim().split("\n").at(-1) || "xdotool refused the input.");
  }
  private at(point: Point): string[] { return [String(Math.round(point.x)), String(Math.round(point.y))]; }
  async click(at: Point, button: MouseButton, count: number, signal: AbortSignal) { await this.run(["mousemove", ...this.at(at), "click", "--repeat", String(Math.max(1, Math.min(3, count))), "--delay", "80", BUTTONS[button]], signal); }
  async move(to: Point, signal: AbortSignal) { await this.run(["mousemove", ...this.at(to)], signal); }
  async drag(from: Point, to: Point, signal: AbortSignal) { await this.run(["mousemove", ...this.at(from), "mousedown", "1", "mousemove", "--sync", ...this.at(to), "mouseup", "1"], signal); }
  async scroll(at: Point, dx: number, dy: number, signal: AbortSignal) {
    const command = ["mousemove", ...this.at(at)];
    if (dy) command.push("click", "--repeat", String(steps(dy)), dy > 0 ? "5" : "4");
    if (dx) command.push("click", "--repeat", String(steps(dx)), dx > 0 ? "7" : "6");
    await this.run(command, signal);
  }
  async key(keys: ParsedKeys, signal: AbortSignal) { await this.run(["key", "--clearmodifiers", xdotoolKeys(keys)], signal); }
  async type(text: string, signal: AbortSignal) { await this.run(["type", "--delay", "12", "--", text], signal); }
  async openApp(name: string, signal: AbortSignal) {
    const result = await this.exec("/usr/bin/gtk-launch", [name.toLowerCase()], { signal, timeoutMs: 15_000 }).catch(() => ({ code: 1, stdout: "", stderr: "" }));
    if (result.code !== 0) throw new Error(`No app named "${name}" could be opened. Try its desktop file name, such as firefox.`);
  }
  async openUrl(url: string) { await this.apis.openExternal(url); }
}
