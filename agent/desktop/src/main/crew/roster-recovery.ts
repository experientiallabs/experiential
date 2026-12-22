import { readdir, readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { BACKUP_DIR, BACKUP_NAME, checkedRoster } from "./backups.js";

/**
 * A roster file that does not read at launch: it is moved aside (never saved over), the app starts
 * with an empty roster, and the newest dated copy that reads is offered for restoring.
 */
export interface RosterRecovery {
  /** Where the damaged file was moved. */
  damaged: string;
  /** The newest readable dated copy, or null when there is none. */
  copy: { name: string; at: number; bots: number; channels: number } | null;
}

const at = (name: string) => {
  const match = /^roster-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-(\d{3})\.json$/.exec(name);
  return match ? new Date(+match[1]!, +match[2]! - 1, +match[3]!, +match[4]!, +match[5]!, +match[6]!, +match[7]!).getTime() : 0;
};

/** Checks `<crewRoot>/roster.json`; returns null when it reads (or there is none yet). */
export async function recoverDamagedRoster(crewRoot: string, now = Date.now()): Promise<RosterRecovery | null> {
  const file = join(crewRoot, "roster.json");
  const text = await readFile(file, "utf8").catch(() => null);
  if (text === null) return null;
  // Only a file that is not a JSON object is damaged: older roster shapes are the store's to migrate.
  try { const value = JSON.parse(text) as unknown; if (value && typeof value === "object" && !Array.isArray(value)) return null; } catch { /* damaged: below */ }
  const damaged = join(crewRoot, `roster.damaged-${now}.json`);
  await rename(file, damaged);
  const names = (await readdir(join(crewRoot, BACKUP_DIR)).catch(() => [] as string[])).filter((name) => BACKUP_NAME.test(name)).sort().reverse();
  for (const name of names) {
    const copy = await readFile(join(crewRoot, BACKUP_DIR, name), "utf8").catch(() => null);
    if (copy === null) continue;
    try {
      const roster = checkedRoster(copy);
      return { damaged, copy: { name, at: at(name), bots: roster.bots.length, channels: roster.channels.length } };
    } catch { /* an unreadable copy: the next older one */ }
  }
  return { damaged, copy: null };
}

/** Puts the offered copy back as the roster. */
export async function restoreRosterCopy(crewRoot: string, name: string): Promise<void> {
  if (!BACKUP_NAME.test(name)) throw new Error("Choose a dated copy of the roster.");
  const text = await readFile(join(crewRoot, BACKUP_DIR, name), "utf8");
  checkedRoster(text);
  await writeFile(join(crewRoot, "roster.json"), text, { mode: 0o600 });
}
