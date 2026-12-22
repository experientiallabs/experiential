import { dirname, join } from "node:path";
import type { CrewBot } from "../../shared.js";
import type { DesktopSettings, SandboxDesktopApi } from "../crew/computer/desktop-api.js";
import { CliDesktopHost, type DesktopHost } from "../crew/computer/desktop-host.js";
import { DesktopManager, SHARED_KEY } from "../crew/computer/desktop-manager.js";
import { StubDesktopHost } from "../crew/computer/desktop-stub.js";
import { ViewerRelay } from "../crew/computer/relay.js";
import { LocalSandboxes } from "../crew/computer/sandbox.js";
import type { ComputerDriver } from "../crew/computer/types.js";
import { ViewerWindows, type ViewerElectron } from "../crew/computer/viewer-window.js";
import { defineCrewFeature, type CrewFeature, type CrewFeatureContext } from "./types.js";

/** The Electron pieces this feature uses, injected for tests (imported lazily, like the computer platform). */
export interface DesktopElectron extends ViewerElectron {
  pickFolder(): Promise<string | null>;
  openPath(path: string): Promise<void>;
}

async function electronPieces(): Promise<DesktopElectron> {
  const { BrowserWindow, dialog, session, shell } = await import("electron");
  return {
    BrowserWindow: BrowserWindow as unknown as ViewerElectron["BrowserWindow"],
    session: session as unknown as ViewerElectron["session"],
    async pickFolder() {
      const result = await dialog.showOpenDialog({ title: "Share a folder with the private desktop", properties: ["openDirectory", "createDirectory"] });
      return result.canceled ? null : result.filePaths[0] ?? null;
    },
    async openPath(path) { if (await shell.openPath(path)) throw new Error("Could not open that folder."); },
  };
}

/** `EXP_CODE_DESKTOP_SANDBOX=stub` simulates the runtime (CI has no Docker); `stub-missing` simulates none running. */
export function desktopHostFor(env: NodeJS.ProcessEnv): DesktopHost {
  const mode = env.EXP_CODE_DESKTOP_SANDBOX?.trim();
  if (mode === "stub" || mode === "stub-missing") return new StubDesktopHost(env.EXP_CODE_DESKTOP_SANDBOX_VNC, 120, mode === "stub");
  return new CliDesktopHost(new LocalSandboxes());
}

export interface SandboxDesktopOptions {
  host?: DesktopHost;
  electron?: () => Promise<DesktopElectron>;
  /** Where the viewer page's files are (the built renderer folder). */
  pageDir?: string;
  /** How often the idle stop looks; a tenth of the shortest window. */
  idleCheckMs?: number;
  env?: NodeJS.ProcessEnv;
}

/** The bot folder the computer feature mounts at /work (shared with `sandbox_exec`). */
export const desktopFolder = (ctx: CrewFeatureContext, key: string) => join(dirname(ctx.dataDir), "computer", "sandbox", key.replace(/[^A-Za-z0-9-]/g, ""));

/** The private desktop feature and the computer driver for a bot whose place is "sandbox". */
export function createSandboxDesktopFeature(options: SandboxDesktopOptions = {}): { feature: CrewFeature; driverFor(botId: string): ComputerDriver; manager(): DesktopManager | null } {
  const env = options.env ?? process.env;
  const host = options.host ?? desktopHostFor(env);
  const electron = options.electron ?? (() => {
    // The stub runtime also stubs the folder dialog: EXP_CODE_DESKTOP_SANDBOX_PICK is the folder it "picks".
    const picked = env.EXP_CODE_DESKTOP_SANDBOX?.startsWith("stub") ? env.EXP_CODE_DESKTOP_SANDBOX_PICK : undefined;
    return electronPieces().then((pieces) => picked === undefined ? pieces : { ...pieces, pickFolder: async () => picked || null });
  });
  const pageDir = options.pageDir ?? join(typeof __dirname === "string" ? __dirname : process.cwd(), "renderer");
  const relay = new ViewerRelay((target) => host.tunnel(target), pageDir);
  const viewers = new ViewerWindows(electron, () => relay.origin);
  let manager: DesktopManager | null = null;
  // A simulated runtime (tests) may shorten the idle minute: EXP_CODE_DESKTOP_SANDBOX_MINUTE_MS.
  const shortMinute = Number(env.EXP_CODE_DESKTOP_SANDBOX_MINUTE_MS);
  const minuteMs = env.EXP_CODE_DESKTOP_SANDBOX?.startsWith("stub") && Number.isInteger(shortMinute) && shortMinute >= 200 && shortMinute <= 60_000 ? shortMinute : 60_000;
  let timer: ReturnType<typeof setInterval> | null = null;
  const need = () => { if (!manager) throw new Error("Private desktops are still starting."); return manager; };
  const botOf = (ctx: CrewFeatureContext, id: unknown): CrewBot => {
    const bot = typeof id === "string" ? ctx.roster().bots.find((entry) => entry.id === id) : undefined;
    if (!bot) throw new Error("This bot no longer exists.");
    return bot;
  };
  /** The desktops a run's bots use: the bot's own, or every channel member's. */
  const runKeys = (ctx: CrewFeatureContext, chat: { kind: string; id: string }): string[] => {
    const roster = ctx.roster();
    const ids = chat.kind === "bot" ? [chat.id] : roster.channels.find((channel) => channel.id === chat.id)?.memberIds ?? [];
    return [...new Set(ids.map((id) => need().keyFor(id)))];
  };
  const runs = new Map<string, string[]>();

  const feature = defineCrewFeature<SandboxDesktopApi>({
    id: "sandbox-desktop",
    title: "Private desktops",
    async onReady(ctx) {
      manager = new DesktopManager({
        host,
        folderFor: (key) => desktopFolder(ctx, key === SHARED_KEY ? "shared" : key),
        save: (settings) => ctx.writeJson("settings.json", settings),
        emit: (name, payload) => ctx.emit(name, payload),
        botName: (id) => ctx.roster().bots.find((bot) => bot.id === id)?.name ?? null,
        viewers, relay,
        pickFolder: async () => (await electron()).pickFolder(),
        openPath: async (path) => (await electron()).openPath(path),
        minuteMs,
      });
      manager.load(await ctx.readJson<Partial<DesktopSettings>>("settings.json", {}));
      // A bot deleted while the app quit or crashed mid-removal: finish taking its desktop away.
      if (manager.current.pendingRemovals?.length) void manager.resumeRemovals().catch(() => {});
      const check = options.idleCheckMs ?? Math.min(30_000, minuteMs / 2);
      timer = setInterval(() => void manager?.idleTick().catch(() => {}), check);
      timer.unref?.();
    },
    onRunStart(run, ctx) { const keys = runKeys(ctx, run.chat); runs.set(run.runId, keys); need().runStarted(keys); },
    onRunEnd(run) { const keys = runs.get(run.runId); runs.delete(run.runId); if (keys) need().runEnded(keys); },
    async onRemoved(kind, record) { if (kind === "bot") await need().botRemoved(record.id); },
    handlers: {
      overview: () => need().overview(),
      checkAgain: () => need().checkAgain(),
      async prepareImage() { await need().prepareImage(); return need().overview(); },
      async buildCommand() { return need().buildCommand((await host.detect())?.name ?? "docker"); },
      status: (ctx, botId) => need().status(botOf(ctx, botId).id),
      act(ctx, botId, action) {
        if (action !== "create" && action !== "start" && action !== "stop" && action !== "replace" && action !== "remove") throw new Error("Unknown desktop action.");
        return need().act(botOf(ctx, botId).id, action);
      },
      removeContainer(_ctx, container) {
        if (typeof container !== "string" || !/^exp-crew-[a-z0-9-]{1,40}$/.test(container)) throw new Error("Choose a desktop from the list.");
        return need().removeContainer(container);
      },
      openViewer: (ctx, botId, watchOnly) => need().openViewer(botOf(ctx, botId).id, watchOnly === true),
      openTwo: (ctx, first, second) => need().openTwo(botOf(ctx, first).id, botOf(ctx, second).id),
      closeViewer: async (ctx, botId) => { need().closeViewer(botOf(ctx, botId).id); },
      thumbnail: (ctx, botId, since) => need().thumbnail(botOf(ctx, botId).id, typeof since === "string" ? since : null),
      setSettings(_ctx, change) {
        if (!change || typeof change !== "object") throw new Error("Invalid settings.");
        const { isolation, idleMinutes } = change as Record<string, unknown>;
        return need().setSettings({ isolation, idleMinutes });
      },
      setKeepRunning: (ctx, botId, on) => need().setKeepRunning(botOf(ctx, botId).id, on === true),
      addFolder: (ctx, botId, readOnly) => need().addFolder(botOf(ctx, botId).id, readOnly !== false),
      setFolderAccess(ctx, botId, path, readOnly) {
        if (typeof path !== "string" || typeof readOnly !== "boolean") throw new Error("Choose a shared folder.");
        return need().setFolderAccess(botOf(ctx, botId).id, path, readOnly);
      },
      removeFolder(ctx, botId, path) {
        if (typeof path !== "string") throw new Error("Choose a shared folder.");
        return need().removeFolder(botOf(ctx, botId).id, path);
      },
      openFolder: (ctx, botId) => need().openFolder(botOf(ctx, botId).id),
    },
  });
  return {
    feature,
    driverFor: (botId) => need().driverFor(botId),
    manager: () => manager,
  };
}

const instance = createSandboxDesktopFeature();
/** Registered in `crew-features/index.ts`. */
export const sandboxDesktop = instance.feature;
/** The computer driver for a bot whose place is "sandbox": the computer_* tools act inside its private desktop. */
export const sandboxDesktopDriver = (botId: string): ComputerDriver => instance.driverFor(botId);
