import { join } from "node:path";
import { translate } from "../../../renderer/crew/locales/index.js";
import { notifyCrew, runningShell } from "../shell/index.js";
import { defineCrewFeature, type CrewFeatureContext } from "../types.js";
import { electronUpdatesPlatform } from "./electron.js";
import { attachUpdatesPlatform, updatesPlatform, type UpdatesPlatform } from "./platform.js";
import type { UpdatePrefs, UpdatesApi, UpdateStatus } from "./types.js";
import { Updater } from "./updater.js";

export type { UpdatesApi, UpdateStatus };

let instance: Updater | null = null;
/** Runs counted through the run hooks: an idle install never interrupts a bot. */
const running = new Set<string>();

function updater(): Updater {
  if (!instance) throw new Error("Updates are not available in this window.");
  return instance;
}

/** Starts the updater on a platform. The feature's onReady calls it with Electron's; tests pass a fake. */
export async function startUpdater(ctx: CrewFeatureContext, platform: UpdatesPlatform, fetcher: typeof fetch = fetch): Promise<Updater> {
  instance?.stop();
  const t = (key: string, vars?: Record<string, string>) => translate(runningShell()?.locale ?? "en", key, vars);
  const next = new Updater({
    store: ctx, dir: join(ctx.dataDir, "downloads"), platform, fetch: fetcher,
    feedUrl: process.env.EXP_CODE_DESKTOP_UPDATE_FEED || undefined,
    activeRuns: () => running.size,
    notify: (kind, version) => notifyCrew({ kind: "info", title: t(kind === "ready" ? "updates.notice.readyTitle" : "updates.notice.availableTitle", { version }),
      body: t(kind === "ready" ? "updates.notice.readyBody" : "updates.notice.availableBody", { version }) }),
    changed: (status) => ctx.emit("changed", status),
  });
  instance = next;
  platform.onResume(() => { if (instance === next) next.resumed(); });
  await next.start();
  return next;
}

const prefsOf = (value: unknown): Partial<UpdatePrefs> => {
  const raw = (value ?? {}) as Record<string, unknown>;
  const result: Partial<UpdatePrefs> = {};
  if (typeof raw.auto === "boolean") result.auto = raw.auto;
  if (typeof raw.idleInstall === "boolean") result.idleInstall = raw.idleInstall;
  return result;
};

export const updatesFeature = defineCrewFeature<UpdatesApi>({
  id: "updates",
  title: "Crew",
  handlers: {
    status: () => updater().status(),
    check: () => updater().check(),
    download: () => updater().download(),
    install: () => updater().install(),
    setPrefs: (_ctx, prefs) => updater().setPrefs(prefsOf(prefs)),
    dismissProblem: () => updater().dismissProblem(),
    openWhatsNew: () => updater().openWhatsNew(),
    dismissWhatsNew: () => updater().dismissWhatsNew(),
  },
  onReady: async (ctx) => {
    const platform = updatesPlatform() ?? await electronUpdatesPlatform();
    if (!platform) return;
    attachUpdatesPlatform(platform);
    await startUpdater(ctx, platform);
  },
  onRunStart: (run) => { running.add(run.runId); },
  onRunEnd: (run) => { running.delete(run.runId); },
});

/** For tests: stops and forgets the updater. */
export function resetUpdaterForTests(): void {
  instance?.stop();
  instance = null;
  running.clear();
  attachUpdatesPlatform(null);
}
