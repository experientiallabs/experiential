/**
 * `exp-code crew serve` and `exp-code crew open`: start the Crew desktop app.
 *
 * `serve` starts it without a window (`--crew-headless`, agent/desktop/src/main/crew/headless.ts):
 * the control socket only, tool requests left waiting (callers see needs_input), pairing refused.
 * Before starting it, serve makes a key, hands the app only its SHA-256 (`EXP_CODE_CREW_SERVE_KEY`,
 * agent/desktop/src/main/crew/control-host.ts) and saves the key as this computer's login, so the
 * CLI that launched the host can use it and nothing else could pair.
 */

import { spawn, type ChildProcess } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, open, readdir, readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { CREW_DATA_ENV, CrewControlClient, CrewControlError, crewShareDir, readCrewDiscovery } from "./crew-client.js";
import { CREW_EXIT, UsageError } from "./crew-args.js";
import { saveLogin } from "./crew-auth.js";
import { call, type Context, printJson, type VerbAction } from "./crew-context.js";
import { osSecretsRefused } from "../auth/os-secrets.js";

export const DESKTOP_EXECUTABLE_ENV = "EXP_CODE_DESKTOP_EXECUTABLE";
/** For a source checkout: the app folder passed to the Electron binary. */
export const DESKTOP_APP_ENV = "EXP_CODE_DESKTOP_APP";
export const SERVE_READY_ENV = "EXP_CODE_CREW_SERVE_READY_TIMEOUT_MS";
const SERVE_KEY_ENV = "EXP_CODE_CREW_SERVE_KEY";
const HEADLESS_SWITCH = "--crew-headless";
const DEFAULT_READY_MS = 60_000;
const LOG_FILE = "serve.log";

/** How long serve waits for the host: EXP_CODE_CREW_SERVE_READY_TIMEOUT_MS, 5 s to 1 h, default 60 s. */
export function readyTimeoutMs(env: NodeJS.ProcessEnv): number {
  const raw = env[SERVE_READY_ENV]?.trim();
  if (raw === undefined || raw === "") return DEFAULT_READY_MS;
  if (!/^\d+$/.test(raw)) throw new UsageError(`${SERVE_READY_ENV} is a number of milliseconds.`);
  const value = Number(raw);
  if (value < 5000 || value > 3_600_000) throw new UsageError(`${SERVE_READY_ENV} is from 5000 to 3600000 milliseconds.`);
  return value;
}

/** Where the installer puts the app (agent/desktop/scripts/distribution.mjs), newest AppImage last. */
export async function installedCandidates(platform: NodeJS.Platform = process.platform, home: string = homedir()): Promise<string[]> {
  if (platform === "darwin") return ["/Applications/EXP Code.app/Contents/MacOS/EXP Code", join(home, "Applications", "EXP Code.app", "Contents", "MacOS", "EXP Code")];
  const images = (await readdir(join(home, "Applications")).catch(() => [] as string[])).filter((name) => /^exp-code-[\d.]+-linux-x64\.AppImage$/.test(name)).sort();
  return ["/opt/EXP Code/exp-code-desktop", "/usr/bin/exp-code-desktop", ...images.reverse().map((name) => join(home, "Applications", name))];
}

/** The app to start, with the arguments before its own switches. */
export async function findDesktop(env: NodeJS.ProcessEnv): Promise<{ command: string; args: string[] }> {
  const configured = env[DESKTOP_EXECUTABLE_ENV]?.trim();
  const app = env[DESKTOP_APP_ENV]?.trim();
  if (configured !== undefined && configured !== "") {
    if (!existsSync(configured)) throw new CrewControlError("not_found", `${DESKTOP_EXECUTABLE_ENV} names ${configured}, which does not exist.`);
    return { command: configured, args: app !== undefined && app !== "" ? [app] : [] };
  }
  for (const candidate of await installedCandidates()) if (existsSync(candidate)) return { command: candidate, args: [] };
  throw new CrewControlError(
    "not_found",
    `Could not find the exp-code desktop app. Install it (${process.platform === "darwin" ? "into /Applications" : "the Debian package, or an AppImage in ~/Applications"}), or set ${DESKTOP_EXECUTABLE_ENV} to its executable.`
  );
}

/** In a test or headless run the app's Chromium uses a mock keychain, never the computer's (auth/os-secrets.ts). */
function testSwitches(ctx: Context): string[] {
  return osSecretsRefused(ctx.env) ? ["--use-mock-keychain"] : [];
}

function appEnv(ctx: Context, extra: NodeJS.ProcessEnv = {}): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...ctx.env, EXP_CODE_DESKTOP_VARIANT: "crew", ...extra };
  // Only a profile the user chose is passed on; otherwise the app uses its own default.
  if (ctx.parsed.values.has("--data-dir") || ctx.env[CREW_DATA_ENV] !== undefined) env[CREW_DATA_ENV] = ctx.dataDir;
  for (const name of ["EXP_CODE_CREW_BOT_ID", "EXP_CODE_CREW_RUN_ID", "EXP_CODE_CREW_TOKEN"]) delete env[name];
  return env;
}

/** The pid of a host that answers in this profile, if one does. */
async function answeringHost(dataDir: string): Promise<{ pid: number; headless: boolean } | undefined> {
  try {
    const discovery = await readCrewDiscovery(dataDir);
    const client = await CrewControlClient.connect(discovery);
    try {
      const hello = (await client.request("hello", {}, AbortSignal.timeout(3000))) as { headless?: boolean };
      return { pid: discovery.pid, headless: hello.headless === true };
    } finally {
      client.close();
    }
  } catch {
    return undefined;
  }
}

async function logTail(path: string): Promise<string> {
  const text = await readFile(path, "utf8").catch(() => "");
  return text.trim().split("\n").slice(-5).join("\n");
}

async function stopHost(ctx: Context): Promise<number> {
  const host = await answeringHost(ctx.dataDir);
  if (host === undefined) {
    if (!ctx.quiet && !ctx.json) ctx.io.stdout.write("No Crew host is running for this profile.\n");
    if (ctx.json) printJson(ctx, { stopped: false });
    return CREW_EXIT.ok;
  }
  if (!host.headless) throw new CrewControlError("forbidden", "The Crew app is open with a window. Quit it from its menu.");
  await call(ctx, "host.quit");
  const until = Date.now() + 30_000;
  while (Date.now() < until && (await answeringHost(ctx.dataDir)) !== undefined) await sleep(200);
  if (ctx.json) printJson(ctx, { stopped: true, pid: host.pid });
  else if (!ctx.quiet) ctx.io.stdout.write(`Stopped the Crew host (pid ${host.pid}).\n`);
  return CREW_EXIT.ok;
}

export const serveVerbs: Record<string, VerbAction> = {
  async serve(ctx) {
    if (ctx.parsed.bools.has("--stop")) {
      if (ctx.parsed.bools.has("--wait")) throw new UsageError("use --wait or --stop, not both.");
      return stopHost(ctx);
    }
    if (ctx.env.EXP_CODE_CREW_BOT_ID !== undefined && ctx.env.EXP_CODE_CREW_BOT_ID !== "") throw new CrewControlError("forbidden", "A bot's run cannot start a Crew host. Run this in your own terminal.");
    const running = await answeringHost(ctx.dataDir);
    if (running !== undefined) {
      throw new CrewControlError("busy", running.headless ? `A Crew host is already serving this profile (pid ${running.pid}). Stop it with exp-code crew serve --stop.` : "The Crew app is already open for this profile; the CLI works with it. Run exp-code crew login if you have no key.");
    }
    const timeout = readyTimeoutMs(ctx.env);
    const desktop = await findDesktop(ctx.env);
    const id = randomBytes(6).toString("hex");
    const secret = randomBytes(32).toString("base64url");
    const hash = createHash("sha256").update(secret).digest("hex");
    const wait = ctx.parsed.bools.has("--wait");
    const share = crewShareDir(ctx.dataDir);
    await mkdir(share, { recursive: true, mode: 0o700 });
    const logPath = join(share, LOG_FILE);
    const log = await open(logPath, "a", 0o600);
    const args = [...desktop.args, HEADLESS_SWITCH, ...testSwitches(ctx), ...(process.platform === "linux" && !ctx.env.DISPLAY && !ctx.env.WAYLAND_DISPLAY ? ["--ozone-platform=headless"] : [])];
    let child: ChildProcess;
    try {
      child = spawn(desktop.command, args, { env: appEnv(ctx, { [SERVE_KEY_ENV]: `${id}:${hash}` }), detached: !wait, stdio: ["ignore", log.fd, wait ? "inherit" : log.fd] });
    } finally {
      await log.close();
    }
    let exited: number | null | undefined;
    child.once("exit", (code) => (exited = code));
    child.once("error", () => (exited = -1));
    const pid = child.pid;
    if (pid === undefined) throw new CrewControlError("failed", `Could not start ${desktop.command}.`);
    const until = Date.now() + timeout;
    let ready = false;
    while (!ready && exited === undefined && Date.now() < until && !ctx.signal.aborted) {
      const host = await answeringHost(ctx.dataDir);
      ready = host !== undefined && host.pid === pid;
      if (!ready) await sleep(250);
    }
    if (!ready) {
      if (exited === undefined) child.kill("SIGTERM");
      if (ctx.signal.aborted) return CREW_EXIT.interrupted;
      const tail = await logTail(logPath);
      if (exited !== undefined) throw new CrewControlError("failed", `The Crew host exited before it was ready${tail ? `:\n${tail}` : "."} (log: ${logPath})`);
      throw new CrewControlError("timeout", `The Crew host was not ready after ${Math.round(timeout / 1000)}s; stopped it. Log: ${logPath}`);
    }
    await saveLogin(ctx.env, ctx.dataDir, { id, name: "exp-code crew serve", scope: "control", token: `ect_${id}_${secret}`, savedAt: new Date().toISOString() });
    if (ctx.json) printJson(ctx, { pid, dataDir: ctx.dataDir, log: logPath, waiting: wait });
    else if (!ctx.quiet) ctx.io.stdout.write(`Crew is serving without a window (pid ${pid}). ${wait ? "Ctrl-C stops it." : "Stop it with exp-code crew serve --stop."}\n`);
    if (!wait) {
      child.unref();
      return CREW_EXIT.ok;
    }
    const stop = (): void => void child.kill("SIGTERM");
    ctx.signal.addEventListener("abort", stop, { once: true });
    const code = exited !== undefined ? exited : await new Promise<number | null>((done) => child.once("exit", (value) => done(value)));
    ctx.signal.removeEventListener("abort", stop);
    if (ctx.signal.aborted) return CREW_EXIT.interrupted;
    return code === 0 ? CREW_EXIT.ok : CREW_EXIT.failed;
  },

  async start(ctx) { return serveVerbs.open!(ctx); },

  async open(ctx) {
    const desktop = await findDesktop(ctx.env);
    const child = spawn(desktop.command, [...desktop.args, ...testSwitches(ctx)], { env: appEnv(ctx), detached: true, stdio: "ignore" });
    child.unref();
    if (!ctx.quiet && !ctx.json) ctx.io.stdout.write("Opening Crew.\n");
    if (ctx.json) printJson(ctx, { opened: true });
    return CREW_EXIT.ok;
  }
};

