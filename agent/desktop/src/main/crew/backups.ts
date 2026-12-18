import { watch, type FSWatcher } from "node:fs";
import { mkdir, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { ControlError } from "./control.js";

/**
 * Dated copies of `crew/roster.json`, one after every save that changed it, the newest 20 kept in
 * `crew/backups/`. The roster store writes atomically; a directory watch sees each replacement, so
 * the store itself needs no hook. `exp-code crew config backups|restore` read the same folder
 * (names pinned in agent/src/cli/crew-doctor.ts).
 */
export const BACKUP_DIR = "backups";
export const BACKUP_KEEP = 20;
export const BACKUP_NAME = /^roster-\d{8}-\d{6}-\d{3}\.json$/;
const ROSTER_FILE = "roster.json";
const SETTLE_MS = 150;

export interface BackupView { name: string; at: number; bytes: number; bots: number; channels: number }

const pad = (value: number, width = 2) => String(value).padStart(width, "0");
export function backupName(at: number): string {
  const date = new Date(at);
  return `roster-${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}-${pad(date.getMilliseconds(), 3)}.json`;
}

/** The parts of a roster file a backup must have to be restorable. */
export function checkedRoster(text: string): { bots: { conversationId: string }[]; channels: { conversationId: string }[] } {
  let value: unknown;
  try { value = JSON.parse(text); } catch { throw new ControlError("invalid", "This backup is not valid JSON."); }
  const record = value as { version?: unknown; bots?: unknown; channels?: unknown };
  const listOf = (list: unknown) => Array.isArray(list) && list.every((entry) => entry && typeof entry === "object" && typeof (entry as { conversationId?: unknown }).conversationId === "string");
  if (typeof record?.version !== "number" || !listOf(record.bots) || !listOf(record.channels)) throw new ControlError("invalid", "This backup is not a Crew roster.");
  return record as ReturnType<typeof checkedRoster>;
}

export class RosterBackups {
  private watcher: FSWatcher | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private running: Promise<unknown> = Promise.resolve();
  private last = "";
  /** `crewRoot` is `<app data>/crew`. `changed` hears of every new backup (the roster changed). */
  constructor(private readonly crewRoot: string, private readonly changed: () => void = () => {}, private readonly now: () => number = Date.now) {}

  get directory(): string { return join(this.crewRoot, BACKUP_DIR); }

  async start(): Promise<void> {
    await mkdir(this.directory, { recursive: true, mode: 0o700 });
    const newest = (await this.list())[0];
    if (newest) this.last = await readFile(join(this.directory, newest.name), "utf8").catch(() => "");
    await this.backup();
    this.watcher = watch(this.crewRoot, (_event, file) => {
      if (file !== ROSTER_FILE) return;
      if (this.timer) clearTimeout(this.timer);
      this.timer = setTimeout(() => { this.timer = null; void this.backup().catch(() => {}); }, SETTLE_MS);
    });
    this.watcher.on("error", () => {});
  }

  close(): void {
    this.watcher?.close();
    this.watcher = null;
    if (this.timer) clearTimeout(this.timer);
  }

  /** Copies the roster when it differs from the newest backup. Returns the new backup's name. */
  backup(): Promise<string | null> {
    const next = this.running.then(async () => {
      let text: string;
      try { text = await readFile(join(this.crewRoot, ROSTER_FILE), "utf8"); }
      catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return null; throw error; }
      if (text === this.last) return null;
      try { checkedRoster(text); } catch { return null; }
      let at = this.now();
      while ((await stat(join(this.directory, backupName(at))).catch(() => null)) !== null) at += 1;
      const name = backupName(at);
      await writeFile(join(this.directory, name), text, { mode: 0o600, flag: "wx" });
      this.last = text;
      const names = (await readdir(this.directory)).filter((entry) => BACKUP_NAME.test(entry)).sort().reverse();
      for (const old of names.slice(BACKUP_KEEP)) await rm(join(this.directory, old), { force: true });
      this.changed();
      return name;
    });
    this.running = next.catch(() => {});
    return next;
  }

  /** Newest first. */
  async list(): Promise<BackupView[]> {
    const names = (await readdir(this.directory).catch(() => [] as string[])).filter((entry) => BACKUP_NAME.test(entry)).sort().reverse();
    const views: BackupView[] = [];
    for (const name of names) {
      const path = join(this.directory, name);
      const info = await stat(path).catch(() => null);
      if (!info) continue;
      let bots = 0, channels = 0;
      try { const roster = checkedRoster(await readFile(path, "utf8")); bots = roster.bots.length; channels = roster.channels.length; } catch { /* Listed, but restore refuses it. */ }
      views.push({ name, at: info.mtimeMs, bytes: info.size, bots, channels });
    }
    return views;
  }

  /** A backup's text, by name or `latest`. */
  async read(name: unknown): Promise<{ name: string; text: string }> {
    if (typeof name !== "string" || !name.trim()) throw new ControlError("invalid", "Name a backup, or say latest.");
    const wanted = name.trim() === "latest" ? (await this.list())[0]?.name : name.trim();
    if (!wanted) throw new ControlError("not_found", "There are no roster backups yet.");
    if (!BACKUP_NAME.test(wanted)) throw new ControlError("invalid", `"${wanted}" is not a backup name. Run exp-code crew config backups.`);
    try { return { name: wanted, text: await readFile(join(this.directory, wanted), "utf8") }; }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") throw new ControlError("not_found", `No backup is named ${wanted}.`);
      throw error;
    }
  }
}
