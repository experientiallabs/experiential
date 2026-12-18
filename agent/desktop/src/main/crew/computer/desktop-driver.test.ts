import { expect, it, vi } from "vitest";
import { SandboxDesktopDriver, xdotoolKeys } from "./desktop-driver.js";
import type { DesktopHost, ExecOptions } from "./desktop-host.js";
import { encodePng } from "./png.js";
import { parseKeys } from "./types.js";

function driver(ready = async () => {}) {
  const calls: { command: string[]; options: ExecOptions }[] = [];
  const host = {
    exec: vi.fn(async (_name: string, command: string[], options: ExecOptions) => {
      calls.push({ command, options });
      if (command[0] === "sh") return { code: 0, stdout: encodePng(2, 2, new Uint8Array(12)).toString("base64"), stderr: "" };
      return { code: 0, stdout: "", stderr: "" };
    }),
  } as unknown as DesktopHost;
  const touch = vi.fn();
  return { driver: new SandboxDesktopDriver({ host, container: () => "exp-crew-a", ensureReady: ready, touch }), calls, touch };
}
const signal = () => new AbortController().signal;

it("maps Mac chords to the Linux desktop's keys", () => {
  expect(xdotoolKeys(parseKeys("cmd+shift+t"))).toBe("ctrl+shift+t");
  expect(xdotoolKeys(parseKeys("Return"))).toBe("Return");
  expect(xdotoolKeys(parseKeys("option+left"))).toBe("alt+Left");
  expect(xdotoolKeys(parseKeys("ctrl+cmd+c"))).toBe("ctrl+c");
  expect(xdotoolKeys(parseKeys("f5"))).toBe("F5");
  expect(xdotoolKeys(parseKeys("pagedown"))).toBe("Next");
});

it("acts with xdotool as the desktop user on its display, inside the screen", async () => {
  const { driver: desk, calls, touch } = driver();
  await desk.click({ x: 2000, y: -5 }, "right", 2, signal());
  expect(calls[0]!.command).toEqual(["xdotool", "mousemove", "1279", "0", "click", "--repeat", "2", "--delay", "80", "3"]);
  expect(calls[0]!.options).toMatchObject({ user: "desk", env: { DISPLAY: ":1" } });
  await desk.scroll({ x: 10, y: 10 }, 0, 120, signal());
  expect(calls[1]!.command).toEqual(["xdotool", "mousemove", "10", "10", "click", "--repeat", "3", "5"]);
  await desk.type("hello -- world", signal());
  expect(calls[2]!.command).toEqual(["xdotool", "type", "--delay", "12", "--", "hello -- world"]);
  await desk.drag({ x: 1, y: 2 }, { x: 3, y: 4 }, signal());
  expect(calls[3]!.command.join(" ")).toBe("xdotool mousemove 1 2 mousedown 1 mousemove --sync 3 4 mouseup 1");
  expect(touch).toHaveBeenCalled();
});

it("captures the display scaled to the width asked, keeping the screen's shape", async () => {
  const { driver: desk, calls } = driver();
  const frame = await desk.capture(640, "jpeg", signal());
  expect(frame).toMatchObject({ width: 640, height: 400, mimeType: "image/jpeg" });
  expect(calls[0]!.command[2]).toBe("import -window root -resize 640x400! -quality 80 jpeg:- | base64 -w0");
  expect((await desk.capture(4000, "png", signal())).width).toBe(1280);
  expect(desk.screenSize()).toEqual({ width: 1280, height: 800 });
});

it("opens only the browser and the terminal, and only web addresses", async () => {
  const { driver: desk, calls } = driver();
  await desk.openApp("Google Chrome", signal());
  expect(calls[0]!.command).toEqual(["browser"]);
  expect(calls[0]!.options.detach).toBe(true);
  await expect(desk.openApp("Photoshop", signal())).rejects.toThrow(/web browser and a terminal/);
  await desk.openUrl("https://example.com/a", signal());
  expect(calls[1]!.command).toEqual(["browser", "https://example.com/a"]);
  await expect(desk.openUrl("file:///etc/passwd", signal())).rejects.toThrow(/Only web addresses/);
});

it("is ready once the desktop is, and says what to do when it is not", async () => {
  expect(await driver().driver.permissions()).toEqual({ supported: true, screen: "granted", accessibility: true });
  const missing = driver(async () => { throw new Error("There is no private desktop yet."); }).driver;
  await expect(missing.permissions()).rejects.toThrow(/no private desktop yet/);
});

it("does nothing once stopped", async () => {
  const { driver: desk, calls } = driver();
  const controller = new AbortController(); controller.abort();
  await expect(desk.click({ x: 1, y: 1 }, "left", 1, controller.signal)).rejects.toThrow();
  expect(calls).toHaveLength(0);
});
