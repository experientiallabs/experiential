import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { LinuxComputerDriver } from "./linux-driver.js";
import type { Exec } from "./sandbox.js";

let bin: string;
beforeEach(async () => { bin = await mkdtemp(join(tmpdir(), "xdotool-")); });
afterEach(async () => { await rm(bin, { recursive: true, force: true }); });
const thumbnail = { isEmpty: () => false, getSize: () => ({ width: 1280, height: 720 }), toPNG: () => Buffer.from("png"), toJPEG: () => Buffer.from("jpg") };
const apis = {
  desktopCapturer: { getSources: vi.fn(async () => [{ id: "screen:0", display_id: "7", thumbnail }]) },
  screen: { getPrimaryDisplay: () => ({ id: 7, size: { width: 1920, height: 1080 }, bounds: { x: 0, y: 0, width: 1920, height: 1080 } }) },
  openExternal: vi.fn(async () => {}),
};

it("fails closed on Wayland, without a display, and without xdotool", async () => {
  const exec = vi.fn<Exec>();
  expect(await new LinuxComputerDriver(apis, exec, { XDG_SESSION_TYPE: "wayland", DISPLAY: ":0" }).permissions()).toMatchObject({ supported: false, problem: expect.stringContaining("Wayland") });
  expect(await new LinuxComputerDriver(apis, exec, {}).permissions()).toMatchObject({ supported: false });
  const missing = new LinuxComputerDriver(apis, exec, { DISPLAY: ":0", PATH: bin });
  expect(await missing.permissions()).toMatchObject({ supported: true, screen: "granted", accessibility: false, problem: expect.stringContaining("xdotool") });
  await expect(missing.click({ x: 1, y: 1 }, "left", 1, new AbortController().signal)).rejects.toThrow(/Install xdotool/);
});

it("drives an X11 session with xdotool and captures its display", async () => {
  await writeFile(join(bin, "xdotool"), "#!/bin/sh\n");
  await chmod(join(bin, "xdotool"), 0o755);
  const exec = vi.fn<Exec>(async () => ({ code: 0, stdout: "", stderr: "" }));
  const driver = new LinuxComputerDriver(apis, exec, { DISPLAY: ":0", PATH: bin });
  expect(await driver.permissions()).toEqual({ supported: true, screen: "granted", accessibility: true });
  const signal = new AbortController().signal;
  await driver.click({ x: 10.4, y: 20 }, "right", 2, signal);
  await driver.key({ key: "t", code: 17, modifiers: ["cmd", "shift"] }, signal);
  await driver.type("hi", signal);
  expect(exec.mock.calls.map(([, args]) => args)).toEqual([
    ["mousemove", "10", "20", "click", "--repeat", "2", "--delay", "80", "3"],
    ["key", "--clearmodifiers", "ctrl+shift+t"],
    ["type", "--delay", "12", "--", "hi"],
  ]);
  expect((await driver.capture(1280, "jpeg", signal)).display).toMatchObject({ id: "7", primary: true });
});
