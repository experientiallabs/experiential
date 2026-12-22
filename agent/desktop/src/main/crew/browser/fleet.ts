import { readlink, rm } from "node:fs/promises";
import { basename, join } from "node:path";
import type { CrewBot, CrewRoster } from "../../../shared.js";
import type { BrowserOverview, BrowserSettings, EngineState, PanelTarget, ProfileChoice } from "./api.js";
import { appPorts, EgressGate } from "./egress.js";
import { resolveEngine } from "./engine.js";
import { browserKey, extensionOf, type ProfileStore } from "./profiles.js";
import { BrowserSession, playwrightLauncher, type Launcher, type SessionDeps } from "./session.js";

export const DEFAULT_SETTINGS: BrowserSettings = { enabled: true, idleMinutes: 10, allowLocal: false, proxy: null, nativePages: false };
/**
 * One minute of the idle setting, in ms. Tests shorten it with EXP_CODE_DESKTOP_BROWSER_MINUTE_MS so an
 * idle close can be watched in seconds; the sweep then runs at least twice a shortened minute.
 */
export function minuteMs(env: NodeJS.ProcessEnv): number {
  const value = Number(env.EXP_CODE_DESKTOP_BROWSER_MINUTE_MS);
  return Number.isInteger(value) && value >= 1000 && value <= 60_000 ? value : 60_000;
}
/** After the user types a password or code, bot screenshots of that browser wait this long. */
export const SECRET_COOLDOWN_MS = 60_000;

export interface FleetDeps {
  dataDir: string;
  profiles: ProfileStore;
  settings(): BrowserSettings;
  language(): string;
  roster(): CrewRoster;
  env: NodeJS.ProcessEnv;
  launch?: Launcher;
  emit(name: "panel" | "frame" | "cursor" | "overview", payload: unknown): void;
  /** Saves the pids of running browsers, so a crash of the app never leaves one behind. */
  saveProcesses(list: { pid: number; folder: string }[]): Promise<void>;
}

/** Every bot's built-in browser: one session per profile, started on demand and closed when unused. */
export class BrowserFleet {
  readonly sessions = new Map<string, BrowserSession>();
  private readonly cooldowns = new Map<string, number>();
  private readonly pids = new Map<string, { pid: number; folder: string }>();
  /** The bot that used each browser last: its folder receives the downloads. */
  private readonly lastBot = new Map<string, string>();
  engine: EngineState = { state: "missing" };
  private sweepTimer: ReturnType<typeof setInterval> | null = null;

  constructor(private readonly deps: FleetDeps) {}

  async refreshEngine(): Promise<EngineState> {
    if (this.engine.state === "installing") return this.engine;
    this.engine = await resolveEngine(this.deps.env);
    return this.engine;
  }
  overview(): BrowserOverview {
    const usedBy: Record<string, string[]> = {};
    for (const bot of this.deps.roster().bots) {
      const extension = extensionOf(bot);
      if (extension.profile.startsWith("p-")) (usedBy[extension.profile] ??= []).push(bot.name);
    }
    return { settings: this.deps.settings(), engine: this.engine, profiles: this.deps.profiles.list(), usedBy, language: this.deps.language() };
  }

  bot(botId: unknown): CrewBot {
    const bot = typeof botId === "string" ? this.deps.roster().bots.find((entry) => entry.id === botId) : undefined;
    if (!bot) throw new Error("This bot no longer exists.");
    return bot;
  }
  keyOf(bot: CrewBot, profile: ProfileChoice = extensionOf(bot).profile): string | null {
    return browserKey(bot.id, profile, this.deps.profiles.list());
  }
  folderOf(botId: string): string { return join(this.deps.dataDir, "files", botId.replace(/[^A-Za-z0-9-]/g, "")); }
  /** The bots whose browser is this key (for "shared with" and for profile deletion). */
  botsOn(key: string): CrewBot[] {
    return this.deps.roster().bots.filter((bot) => extensionOf(bot).enabled && this.keyOf(bot) === key);
  }

  target(botId: unknown): PanelTarget {
    const bot = this.bot(botId);
    const extension = extensionOf(bot);
    const key = this.keyOf(bot);
    const shared = extension.profile.startsWith("p-") ? this.deps.profiles.find(extension.profile) : undefined;
    const title = extension.profile === "chrome" ? "Your Chrome" : extension.profile === "temporary" ? "Temporary browser" : shared ? `Browser profile: ${shared.name}` : `${bot.name}'s own browser`;
    const session = key ? this.sessions.get(key) : undefined;
    return {
      botId: bot.id, key, enabled: extension.enabled && this.deps.settings().enabled, profile: extension.profile, title, extensions: extension.extensions === true, recordSteps: extension.recordSteps !== false,
      sharedWith: key ? this.botsOn(key).filter((entry) => entry.id !== bot.id).map((entry) => entry.name) : [],
      state: session ? session.state() : null, folder: this.folderOf(bot.id),
    };
  }

  /** The session of a bot's browser, made (not started) on first use. */
  session(botId: unknown): BrowserSession {
    const bot = this.bot(botId);
    if (!this.deps.settings().enabled) throw new Error("The built-in browser is off in Settings.");
    const key = this.keyOf(bot);
    if (!key) throw new Error(`${bot.name} uses your own Chrome, not the built-in browser.`);
    const existing = this.sessions.get(key);
    if (existing) return existing;
    const folder = this.deps.profiles.folder(key);
    const deps: SessionDeps = {
      key, folder, language: this.deps.language(),
      engine: () => this.refreshEngine(),
      settings: () => this.deps.settings(),
      extensions: () => { const bots = this.botsOn(key); return bots.length > 0 && bots.every((entry) => extensionOf(entry).extensions === true); },
      egress: new EgressGate(() => ({ allowLocal: this.deps.settings().allowLocal, appPorts: appPorts(this.deps.env) })),
      launch: this.deps.launch ?? playwrightLauncher,
      downloads: () => this.folderOf(this.lastBot.get(key) ?? bot.id),
      visited: (site) => this.deps.profiles.visited(key, site),
      changed: (state) => this.deps.emit("panel", state),
      frame: (frame) => this.deps.emit("frame", frame),
      cursor: (mark) => this.deps.emit("cursor", mark),
      process: (pid) => {
        if (pid) this.pids.set(key, { pid, folder }); else this.pids.delete(key);
        void this.deps.saveProcesses([...this.pids.values()]).catch(() => {});
      },
    };
    const session = new BrowserSession(deps);
    this.sessions.set(key, session);
    return session;
  }
  /** The session a bot acts in; its downloads land in that bot's folder. */
  acting(botId: string): BrowserSession {
    const session = this.session(botId);
    this.lastBot.set(session.key, botId);
    return session;
  }

  secretTyped(key: string): void { this.cooldowns.set(key, Date.now() + SECRET_COOLDOWN_MS); }
  inCooldown(key: string): boolean { return (this.cooldowns.get(key) ?? 0) > Date.now(); }

  /** Closes a browser; a temporary one also loses its profile. */
  async close(key: string, status: "stopped" | "asleep" = "stopped"): Promise<void> {
    const session = this.sessions.get(key);
    if (session) await session.close(status);
    if (key.startsWith("tmp-")) {
      await this.deps.profiles.erase(key);
      if (session) { session.dispose(); this.sessions.delete(key); }
    }
  }
  async closeAll(): Promise<void> { await Promise.all([...this.sessions.keys()].map((key) => this.close(key))); }
  async forget(key: string): Promise<void> {
    await this.close(key);
    this.sessions.get(key)?.dispose();
    this.sessions.delete(key);
  }

  /** Closes browsers nobody used for the idle time (never while watched, acting or held). */
  async sweepIdle(now = Date.now()): Promise<void> {
    const minutes = this.deps.settings().idleMinutes;
    if (!minutes) return;
    for (const [key, session] of this.sessions) {
      if (session.status !== "running" || session.watched || session.control.botBusy || session.control.userHolds) continue;
      if (now - session.lastUsed >= minutes * minuteMs(this.deps.env)) await this.close(key, "asleep");
    }
  }
  startSweeping(): void {
    if (this.sweepTimer) return;
    this.sweepTimer = setInterval(() => void this.sweepIdle().catch(() => {}), Math.min(30_000, minuteMs(this.deps.env) / 2));
    this.sweepTimer.unref?.();
  }
  stopSweeping(): void { if (this.sweepTimer) clearInterval(this.sweepTimer); this.sweepTimer = null; }
}

/**
 * Ends browsers a previous run of the app left behind: a saved pid is killed only while its
 * profile's lock still names that pid, so a reused pid of another program is never touched.
 */
export async function sweepLeftovers(list: readonly { pid: number; folder: string }[], kill: (pid: number) => void = (pid) => process.kill(pid, "SIGKILL")): Promise<number> {
  let killed = 0;
  for (const entry of list) {
    if (!Number.isInteger(entry.pid) || entry.pid <= 1 || typeof entry.folder !== "string") continue;
    const owner = await readlink(join(entry.folder, "SingletonLock")).then((target) => Number(/-(\d+)$/.exec(basename(target))?.[1]), () => NaN);
    if (owner !== entry.pid) continue;
    try { kill(entry.pid); killed++; } catch { /* Already gone. */ }
    await rm(join(entry.folder, "SingletonLock"), { force: true }).catch(() => {});
  }
  return killed;
}
