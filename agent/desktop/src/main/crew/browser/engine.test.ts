import { join } from "node:path";
import { expect, it } from "vitest";
import { chromeLocations, chromiumExecutable, EXECUTABLE_ENV, installCommand, playwrightCaches, resolveEngine } from "./engine.js";

const has = (paths: string[]) => async (path: string) => paths.includes(path);

it("prefers the test override, then Google Chrome, then the newest finished Chromium download", async () => {
  expect(await resolveEngine({ [EXECUTABLE_ENV]: "/x/chrome" }, has(["/x/chrome"]))).toEqual({ state: "ready", kind: "custom", path: "/x/chrome" });
  expect((await resolveEngine({ [EXECUTABLE_ENV]: "/missing" }, has([]))).state).toBe("incomplete");
  const chrome = chromeLocations({})[0]!;
  expect(await resolveEngine({}, has([chrome]))).toMatchObject({ state: "ready", kind: "chrome" });
  const cache = playwrightCaches({ PLAYWRIGHT_BROWSERS_PATH: "/pw" })[0]!;
  expect(cache).toBe("/pw");
  const newest = chromiumExecutable(join("/pw", "chromium-1255"))[0]!;
  const older = chromiumExecutable(join("/pw", "chromium-1148"))[0]!;
  const list = async () => ["chromium-1148", "chromium-1255", "ffmpeg-1010"];
  expect(await resolveEngine({ PLAYWRIGHT_BROWSERS_PATH: "/pw" }, has([newest, older, join("/pw", "chromium-1255", "INSTALLATION_COMPLETE")]), list)).toEqual({ state: "ready", kind: "chromium", path: newest });
  expect((await resolveEngine({ PLAYWRIGHT_BROWSERS_PATH: "/pw" }, has([newest]), list)).state).toBe("incomplete");
  expect(await resolveEngine({ PLAYWRIGHT_BROWSERS_PATH: "/pw" }, has([]), async () => [])).toEqual({ state: "missing" });
});

it("installs with playwright-core's own installer, run by the app's binary as Node", () => {
  const command = installCommand("/app/runtime/playwright-core", "/app/Electron");
  expect(command.command).toBe("/app/Electron");
  expect(command.env).toEqual({ ELECTRON_RUN_AS_NODE: "1" });
  expect(command.args[1]).toContain("\"install\", \"--no-shell\", \"chromium\"");
  expect(command.args[1]).toContain("/app/runtime/playwright-core/lib/coreBundle.js");
});
