/**
 * Offline care of a Crew profile, for when the app is not running: `doctor --data [--fix]` and the
 * roster backups of `config backups|restore`.
 *
 * Pinned to the desktop app by name: the roster is `<data>/crew/roster.json`, its backups are
 * `<data>/crew/backups/roster-YYYYMMDD-HHMMSS-mmm.json` (agent/desktop/src/main/crew/backups.ts),
 * conversations are listed in `<data>/conversations/index.json` with their runs under
 * `<data>/conversations/<id>/runs/<run>/` (agent/desktop/src/main/storage.ts).
 */

import { lstat, mkdir, readdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { CONTROL_FILE, crewShareDir } from "./crew-client.js";

export const BACKUP_NAME = /^roster-\d{8}-\d{6}-\d{3}\.json$/;
const LEGACY_KEY_FILE = "control-token";

export interface DataCheck {
  name: string;
  ok: boolean;
  /** A problem `--fix` can repair without losing anything. */
  fixable?: boolean;
  /** A note, never a failure. */
  warning?: boolean;
  detail: string;
}

/** Whether a process is alive (signal 0). */
function alive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === "EPERM";
  }
}

async function readJson(path: string): Promise<{ value?: unknown; missing?: true; error?: string }> {
  let text: string;
  try {
    text = await readFile(path, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return { missing: true };
    return { error: (error as Error).message };
  }
  try {
    return { value: JSON.parse(text) as unknown };
  } catch {
    return { error: "not valid JSON" };
  }
}

/** The app that owns this profile right now, if its discovery file names a live process. */
export async function runningApp(dataDir: string): Promise<number | undefined> {
  const discovery = await readJson(join(crewShareDir(dataDir), CONTROL_FILE));
  const pid = (discovery.value as { pid?: unknown } | undefined)?.pid;
  return typeof pid === "number" && pid > 1 && alive(pid) ? pid : undefined;
}

/** Checks a Crew profile's files; with `fix`, repairs what can be repaired losslessly. */
export async function checkData(dataDir: string, fix: boolean): Promise<DataCheck[]> {
  const checks: DataCheck[] = [];
  const share = crewShareDir(dataDir);
  const owner = await runningApp(dataDir);
  if (fix && owner !== undefined) throw new Error(`The Crew app (pid ${owner}) is running. Quit it (or exp-code crew serve --stop) before repairing its files.`);

  // The roster.
  const roster = await readJson(join(dataDir, "crew", "roster.json"));
  const index = await readJson(join(dataDir, "conversations", "index.json"));
  const conversations = new Set(Array.isArray(index.value) ? (index.value as { id?: unknown }[]).flatMap((entry) => (typeof entry?.id === "string" ? [entry.id] : [])) : []);
  if (index.error !== undefined) checks.push({ name: "conversations", ok: false, detail: `conversations/index.json is damaged (${index.error}).` });
  if (roster.missing) checks.push({ name: "roster", ok: true, detail: "No roster yet (no bots were created)." });
  else if (roster.error !== undefined) checks.push({ name: "roster", ok: false, detail: `crew/roster.json is damaged (${roster.error}). Restore a backup with exp-code crew config restore latest.` });
  else {
    const value = roster.value as { version?: unknown; bots?: unknown; channels?: unknown };
    const bots = Array.isArray(value.bots) ? (value.bots as { id?: unknown; name?: unknown; conversationId?: unknown }[]) : null;
    const channels = Array.isArray(value.channels) ? (value.channels as { name?: unknown; leadId?: unknown; memberIds?: unknown; conversationId?: unknown }[]) : null;
    if (typeof value.version !== "number" || bots === null || channels === null) checks.push({ name: "roster", ok: false, detail: "crew/roster.json is not a Crew roster. Restore a backup with exp-code crew config restore latest." });
    else {
      const ids = new Set(bots.map((bot) => bot.id));
      const missing = [...bots, ...channels].filter((record) => typeof record.conversationId !== "string" || (index.value !== undefined && !conversations.has(record.conversationId))).map((record) => String(record.name));
      const dangling = channels.filter((channel) => !ids.has(channel.leadId) || !Array.isArray(channel.memberIds) || channel.memberIds.some((id) => !ids.has(id))).map((channel) => String(channel.name));
      checks.push({
        name: "roster",
        ok: missing.length === 0 && dangling.length === 0,
        detail:
          missing.length > 0 ? `Conversations are missing for ${missing.join(", ")}. Restore a backup or remove them in the app.`
          : dangling.length > 0 ? `Channels name removed bots: ${dangling.join(", ")}. Edit them in the app.`
          : `${bots.length} bots and ${channels.length} channels, all consistent.`
      });
    }
  }

  // Runs that never wrote an ending (the app was closed or crashed mid-run).
  let unfinished = 0;
  for (const id of conversations) {
    const runs = await readdir(join(dataDir, "conversations", id, "runs")).catch(() => [] as string[]);
    for (const run of runs) {
      const events = await readFile(join(dataDir, "conversations", id, "runs", run, "events.jsonl"), "utf8").catch(() => "");
      if (events !== "" && !events.includes('"type":"run_end"')) unfinished += 1;
    }
  }
  checks.push({
    name: "runs",
    ok: true,
    warning: unfinished > 0,
    detail: unfinished > 0 ? `${unfinished} run${unfinished === 1 ? "" : "s"} ended without a record${owner === undefined ? "; the app marks them interrupted when it opens" : ""}.` : "No unfinished runs."
  });

  // Files a crashed app leaves behind.
  const discovery = await readJson(join(share, CONTROL_FILE));
  const socket = (discovery.value as { socket?: unknown } | undefined)?.socket;
  const stale = !discovery.missing && owner === undefined;
  if (stale) {
    if (fix) {
      await rm(join(share, CONTROL_FILE), { force: true });
      if (typeof socket === "string" && (await lstat(socket).catch(() => null))?.isSocket() === true) await rm(socket, { force: true });
    }
    checks.push({ name: "discovery", ok: fix, fixable: true, detail: fix ? "Removed the discovery file a closed app left." : "A closed app left its discovery file. --fix removes it." });
  }
  if ((await stat(join(share, LEGACY_KEY_FILE)).catch(() => null)) !== null) {
    if (fix) await rm(join(share, LEGACY_KEY_FILE), { force: true });
    checks.push({ name: "old key", ok: fix, fixable: true, detail: fix ? "Removed the shared key file an older app wrote." : "An older app left a shared key file. --fix removes it." });
  }
  return checks;
}

export interface OfflineBackup { name: string; at: number; bytes: number }

export async function listBackups(dataDir: string): Promise<OfflineBackup[]> {
  const dir = join(dataDir, "crew", "backups");
  const names = (await readdir(dir).catch(() => [] as string[])).filter((name) => BACKUP_NAME.test(name)).sort().reverse();
  const out: OfflineBackup[] = [];
  for (const name of names) {
    const info = await stat(join(dir, name)).catch(() => null);
    if (info !== null) out.push({ name, at: info.mtimeMs, bytes: info.size });
  }
  return out;
}

/**
 * Restores a backup with the app closed. The roster it replaces is kept as a backup first, and an
 * unreadable backup is refused before anything changes.
 */
export async function restoreOffline(dataDir: string, wanted: string, dryRun: boolean): Promise<{ name: string; bots: number; channels: number; kept?: string }> {
  const backups = await listBackups(dataDir);
  const name = wanted === "latest" ? backups[0]?.name : wanted;
  if (name === undefined) throw new Error("There are no roster backups yet.");
  if (!BACKUP_NAME.test(name)) throw new Error(`"${name}" is not a backup name. Run exp-code crew config backups.`);
  const dir = join(dataDir, "crew", "backups");
  const text = await readFile(join(dir, name), "utf8").catch(() => {
    throw new Error(`No backup is named ${name}.`);
  });
  const value = (() => {
    try {
      return JSON.parse(text) as { version?: unknown; bots?: unknown; channels?: unknown };
    } catch {
      throw new Error(`${name} is not valid JSON; choose another backup.`);
    }
  })();
  if (typeof value.version !== "number" || !Array.isArray(value.bots) || !Array.isArray(value.channels)) throw new Error(`${name} is not a Crew roster; choose another backup.`);
  const index = await readJson(join(dataDir, "conversations", "index.json"));
  const known = new Set(Array.isArray(index.value) ? (index.value as { id?: unknown }[]).map((entry) => entry?.id) : []);
  const missing = [...value.bots, ...value.channels].filter((record) => !known.has((record as { conversationId?: unknown }).conversationId)).length;
  if (missing > 0) throw new Error(`${name} names ${missing} conversation${missing === 1 ? "" : "s"} that no longer exist; restoring it would leave broken records. Choose a newer backup.`);
  const plan = { name, bots: value.bots.length, channels: value.channels.length };
  if (dryRun) return plan;
  const rosterPath = join(dataDir, "crew", "roster.json");
  let kept: string | undefined;
  const current = await readFile(rosterPath, "utf8").catch(() => undefined);
  if (current !== undefined && current !== text) {
    const now = new Date();
    const pad = (n: number, w = 2) => String(n).padStart(w, "0");
    kept = `roster-${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}-${pad(now.getMilliseconds(), 3)}.json`;
    await mkdir(dir, { recursive: true, mode: 0o700 });
    await writeFile(join(dir, kept), current, { mode: 0o600, flag: "wx" });
  }
  const temporary = `${rosterPath}.${process.pid}.tmp`;
  await writeFile(temporary, text, { mode: 0o600 });
  await rename(temporary, rosterPath);
  return { ...plan, ...(kept !== undefined ? { kept } : {}) };
}
