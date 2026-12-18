import { spawn } from "node:child_process";
import { access, readdir } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import type { EngineState } from "./api.js";

/** Environment override for tests: the browser program the built-in browser runs. */
export const EXECUTABLE_ENV = "EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE";

const exists = async (path: string) => access(path).then(() => true, () => false);

/** Where Playwright keeps the browsers it downloads, per platform. */
export function playwrightCaches(env: NodeJS.ProcessEnv, platform = process.platform, home = homedir()): string[] {
  const roots = env.PLAYWRIGHT_BROWSERS_PATH && env.PLAYWRIGHT_BROWSERS_PATH !== "0" ? [env.PLAYWRIGHT_BROWSERS_PATH] : [];
  if (platform === "darwin") roots.push(join(home, "Library", "Caches", "ms-playwright"));
  else if (platform === "win32") roots.push(join(env.LOCALAPPDATA ?? join(home, "AppData", "Local"), "ms-playwright"));
  else roots.push(join(env.XDG_CACHE_HOME ?? join(home, ".cache"), "ms-playwright"));
  return roots;
}

/** The browser program inside one of Playwright's `chromium-<revision>` folders. */
export function chromiumExecutable(folder: string, platform = process.platform, arch = process.arch): string[] {
  if (platform === "darwin") {
    const app = "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing";
    return [join(folder, arch === "arm64" ? "chrome-mac-arm64" : "chrome-mac-x64", app), join(folder, "chrome-mac", app), join(folder, "chrome-mac", "Chromium.app/Contents/MacOS/Chromium")];
  }
  if (platform === "win32") return [join(folder, "chrome-win64", "chrome.exe"), join(folder, "chrome-win", "chrome.exe")];
  return [join(folder, "chrome-linux64", "chrome"), join(folder, "chrome-linux", "chrome")];
}

/** The user's installed Google Chrome. */
export function chromeLocations(env: NodeJS.ProcessEnv, platform = process.platform, home = homedir()): string[] {
  if (platform === "darwin") return ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", join(home, "Applications/Google Chrome.app/Contents/MacOS/Google Chrome")];
  if (platform === "win32") return [env.PROGRAMFILES, env["PROGRAMFILES(X86)"], env.LOCALAPPDATA].filter((root): root is string => !!root).map((root) => join(root, "Google", "Chrome", "Application", "chrome.exe"));
  return ["/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/opt/google/chrome/chrome"];
}

/**
 * Finds the program for the built-in browser: the test override, then the user's Google Chrome
 * (sites block plain Chromium more often), then the newest Chromium Playwright installed.
 */
export async function resolveEngine(env: NodeJS.ProcessEnv, check: (path: string) => Promise<boolean> = exists, list: (path: string) => Promise<string[]> = (path) => readdir(path).catch(() => [])): Promise<EngineState> {
  const custom = env[EXECUTABLE_ENV];
  if (custom) return await check(custom) ? { state: "ready", kind: "custom", path: custom } : { state: "incomplete", problem: `The browser set in ${EXECUTABLE_ENV} is missing.` };
  for (const path of chromeLocations(env)) if (await check(path)) return { state: "ready", kind: "chrome", path };
  let incomplete = false;
  for (const root of playwrightCaches(env)) {
    const folders = (await list(root)).filter((name) => /^chromium-\d+$/.test(name)).sort((a, b) => Number(b.slice(9)) - Number(a.slice(9)));
    for (const folder of folders) {
      for (const path of chromiumExecutable(join(root, folder))) {
        if (!await check(path)) continue;
        if (await check(join(root, folder, "INSTALLATION_COMPLETE"))) return { state: "ready", kind: "chromium", path };
        incomplete = true;
      }
    }
  }
  return incomplete ? { state: "incomplete", problem: "The browser download did not finish." } : { state: "missing" };
}

/**
 * Downloads Playwright's Chromium with playwright-core's own installer, run by this app's binary
 * in Node mode. `driverDir` is the folder of the bundled playwright-core.
 */
export function installCommand(driverDir: string, execPath = process.execPath): { command: string; args: string[]; env: Record<string, string> } {
  const script = `const { libCli } = require(${JSON.stringify(join(driverDir, "lib", "coreBundle.js"))}); const { program } = require(${JSON.stringify(join(driverDir, "lib", "utilsBundle.js"))}); libCli.decorateProgram(program); program.parse(["node", "playwright", "install", "--no-shell", "chromium"]);`;
  return { command: execPath, args: ["-e", script], env: { ELECTRON_RUN_AS_NODE: "1" } };
}

/** The bundled playwright-core folder: next to the app's main script when packaged, else node_modules. */
export async function driverFolder(): Promise<string | null> {
  const here = typeof __dirname === "string" ? __dirname : process.cwd();
  for (const candidate of [join(here, "runtime", "playwright-core"), join(process.cwd(), "node_modules", "playwright-core")]) {
    if (await exists(join(candidate, "lib", "coreBundle.js"))) return candidate;
  }
  return null;
}

/** Runs the installer; resolves when it exits cleanly. */
export async function installChromium(signal: AbortSignal): Promise<void> {
  const folder = await driverFolder();
  if (!folder) throw new Error("This build of the app cannot install the browser. Install Google Chrome instead.");
  const { command, args, env } = installCommand(folder);
  await new Promise<void>((resolve, reject) => {
    const child = spawn(command, args, { env: { ...process.env, ...env }, stdio: ["ignore", "ignore", "pipe"], signal });
    let errors = "";
    child.stderr.on("data", (chunk: Buffer) => { errors = (errors + chunk.toString()).slice(-2000); });
    child.on("error", reject);
    child.on("exit", (code) => code === 0 ? resolve() : reject(new Error(`The browser download stopped${errors.trim() ? `: ${errors.trim().split("\n").at(-1)}` : "."}`)));
  });
}
