import { randomUUID } from "node:crypto";
import { readFile, rm } from "node:fs/promises";
import { basename, join } from "node:path";
import { backupEncrypted } from "../crew/backup-archive.js";
import { OUTCOME_FILE, type RestoreOutcome } from "../crew/backup-restore.js";
import { BACKUP_EXCLUDES, BACKUP_EXTENSION, cancelRestore, checkBackup, collectBackup, pendingRestore, profileOf, readBackupFile, stageRestore,
  summarize, writeBackup, type BackupSummary, type CheckedBackup } from "../crew/backup.js";
import { checkedCleanup, cleanupLogs, measureStorage, NO_CLEANUP, type CleanupResult, type LogCleanup, type StorageUsage } from "../crew/storage-usage.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

export type { BackupSummary, CleanupResult, LogCleanup, RestoreOutcome, StorageUsage };

export interface BackupStatus {
  /** A restore that applies when the app opens next. */
  pending: { stagedAt: number; summary: { bots: string[]; channels: string[]; createdAt: number } } | null;
  /** What the last restore did, until dismissed. */
  outcome: RestoreOutcome | null;
  excludes: readonly string[];
}

/** What the renderer's backup and storage screens call (`crewFeature<BackupApi>("backup")`). */
export interface BackupApi {
  status(): Promise<BackupStatus>;
  /** Asks where to save, then writes the backup; null when the person cancels. */
  exportBackup(password: string | null): Promise<{ path: string; summary: BackupSummary } | null>;
  /** Asks for a backup file; null when the person cancels. */
  chooseBackup(): Promise<{ token: string; name: string; encrypted: boolean } | null>;
  /** Opens and checks the chosen file in full; nothing changes yet. */
  checkBackup(token: string, password: string | null): Promise<BackupSummary>;
  /** Stages the checked backup to replace the profile on the next start. */
  stageRestore(token: string): Promise<BackupStatus>;
  cancelRestore(): Promise<BackupStatus>;
  dismissOutcome(): Promise<void>;
  restart(): Promise<void>;
  usage(): Promise<StorageUsage>;
  cleanup(): Promise<LogCleanup>;
  setCleanup(settings: LogCleanup): Promise<LogCleanup>;
  cleanNow(): Promise<CleanupResult>;
}

/** Backups opened in this session, by token. Each is kept only until it is staged or replaced. */
const opened = new Map<string, { file: Buffer; name: string; checked?: CheckedBackup }>();
const CLEANUP_FILE = "cleanup.json";
const DAY = 86_400_000;
let sweep: NodeJS.Timeout | null = null;

const passwordOf = (value: unknown): string | null => {
  if (value === null || value === undefined || value === "") return null;
  if (typeof value !== "string" || value.length > 1024) throw new Error("Use a password of up to 1,024 characters.");
  if (value.length < 8) throw new Error("Use a password of at least 8 characters, or none.");
  return value;
};

async function status(ctx: CrewFeatureContext): Promise<BackupStatus> {
  const paths = profileOf(ctx.dataDir);
  const staged = await pendingRestore(paths);
  let outcome: RestoreOutcome | null = null;
  try { outcome = JSON.parse(await readFile(join(paths.restore, OUTCOME_FILE), "utf8")) as RestoreOutcome; } catch { /* none yet */ }
  return { excludes: BACKUP_EXCLUDES, outcome,
    pending: staged ? { stagedAt: staged.stagedAt, summary: { bots: staged.manifest.bots, channels: staged.manifest.channels, createdAt: staged.manifest.createdAt } } : null };
}

async function clean(ctx: CrewFeatureContext): Promise<CleanupResult> {
  const settings = await ctx.readJson<LogCleanup>(CLEANUP_FILE, NO_CLEANUP);
  const busy = new Set(ctx.app.activeRuns().map((run) => run.conversationId));
  const result = await cleanupLogs(profileOf(ctx.dataDir), ctx.roster(), settings, busy, (id) => {
    try { return ctx.app.conversation(id).runs; } catch { return []; }
  });
  if (result.removed || result.trimmed) ctx.emit("cleaned", result);
  return result;
}

/**
 * Whole-profile backup and restore, and the storage page: what Crew's folders use per bot and
 * channel, and the optional cleanup of old run event logs (run at start and once a day while open).
 */
export const backup = defineCrewFeature<BackupApi>({
  id: "backup",
  title: "Backup",
  handlers: {
    status: (ctx) => status(ctx),
    exportBackup: async (ctx, password) => {
      const secret = passwordOf(password);
      const day = new Date().toISOString().slice(0, 10);
      const path = await ctx.app.dialogs.save({ title: "Save a Crew backup", defaultName: `crew-backup-${day}.${BACKUP_EXTENSION}`, filters: [{ name: "Crew backup", extensions: [BACKUP_EXTENSION] }] });
      if (path === null) return null;
      const collected = await collectBackup(profileOf(ctx.dataDir), ctx.roster(), ctx.app.version, (id) => ctx.app.conversation(id).workspace);
      return { path, summary: await writeBackup(path, collected, secret) };
    },
    chooseBackup: async (ctx) => {
      const path = await ctx.app.dialogs.open({ title: "Choose a Crew backup", filters: [{ name: "Crew backup", extensions: [BACKUP_EXTENSION] }] });
      if (path === null) return null;
      const file = await readBackupFile(path);
      const encrypted = backupEncrypted(file);
      opened.clear();
      const token = randomUUID();
      opened.set(token, { file, name: basename(path) });
      return { token, name: basename(path), encrypted };
    },
    checkBackup: async (ctx, token, password) => {
      const entry = typeof token === "string" ? opened.get(token) : undefined;
      if (!entry) throw new Error("Choose the backup file again.");
      entry.checked = await checkBackup(entry.file, typeof password === "string" && password ? password : null);
      return summarize(entry.checked.manifest, entry.checked.entries);
    },
    stageRestore: async (ctx, token) => {
      const entry = typeof token === "string" ? opened.get(token) : undefined;
      if (!entry?.checked) throw new Error("Open and check the backup first.");
      if (ctx.app.activeRuns().length) throw new Error("Stop the bots that are working before restoring a backup.");
      await stageRestore(profileOf(ctx.dataDir), entry.checked);
      opened.clear();
      return status(ctx);
    },
    cancelRestore: async (ctx) => { await cancelRestore(profileOf(ctx.dataDir)); return status(ctx); },
    dismissOutcome: async (ctx) => { await rm(join(profileOf(ctx.dataDir).restore, OUTCOME_FILE), { force: true }); },
    restart: async (ctx) => {
      if (!ctx.app.restart) throw new Error("Quit and open the app again to finish the restore.");
      ctx.app.restart();
    },
    usage: (ctx) => measureStorage(profileOf(ctx.dataDir), ctx.roster(), (id) => {
      try { const conversation = ctx.app.conversation(id); return conversation.temporary ? conversation.workspace : null; } catch { return null; }
    }),
    cleanup: (ctx) => ctx.readJson<LogCleanup>(CLEANUP_FILE, NO_CLEANUP),
    setCleanup: async (ctx, settings) => {
      const checked = checkedCleanup(settings);
      await ctx.writeJson(CLEANUP_FILE, checked);
      return checked;
    },
    cleanNow: (ctx) => clean(ctx),
  },
  async onReady(ctx) {
    await clean(ctx);
    if (sweep) clearInterval(sweep);
    sweep = setInterval(() => { void clean(ctx).catch(() => {}); }, DAY);
    sweep.unref();
  },
});
