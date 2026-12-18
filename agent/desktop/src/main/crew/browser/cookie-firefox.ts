import { access, copyFile, mkdtemp, readFile, rm } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { isAbsolute, join } from "node:path";
import { ImportProblem, type ImportedCookie } from "./cookie-types.js";
import { siteOf } from "./sites.js";

/** A Firefox profile with a cookie database. */
export interface FirefoxProfile { name: string; folder: string }

/** Where Firefox keeps `profiles.ini`, per platform. */
export function firefoxRoot(platform = process.platform, home = homedir()): string | null {
  if (platform === "darwin") return join(home, "Library", "Application Support", "Firefox");
  if (platform === "linux") return join(home, ".mozilla", "firefox");
  return null;
}

/** The profiles a `profiles.ini` lists, as `[Profile<n>]` sections with Name, Path and IsRelative. */
export function parseProfilesIni(text: string, root: string): FirefoxProfile[] {
  const profiles: FirefoxProfile[] = [];
  let section: Record<string, string> | null = null;
  const flush = () => {
    if (!section?.Path) return;
    const relative = section.IsRelative !== "0";
    if (relative && (section.Path.split(/[\\/]/).includes("..") || isAbsolute(section.Path))) return;
    profiles.push({ name: section.Name || section.Path, folder: relative ? join(root, section.Path) : section.Path });
  };
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    const header = /^\[(.+)\]$/.exec(line);
    if (header) { flush(); section = /^Profile\d+$/.test(header[1]!) ? {} : null; continue; }
    const pair = /^([^=]+)=(.*)$/.exec(line);
    if (pair && section) section[pair[1]!.trim()] = pair[2]!.trim();
  }
  flush();
  return profiles;
}

const exists = (path: string) => access(path).then(() => true, () => false);

/** Firefox's profiles that have a cookie database. */
export async function firefoxProfiles(root = firefoxRoot()): Promise<FirefoxProfile[]> {
  if (!root) return [];
  let text: string;
  try { text = await readFile(join(root, "profiles.ini"), "utf8"); } catch { return []; }
  const found: FirefoxProfile[] = [];
  for (const profile of parseProfilesIni(text, root)) if (await exists(join(profile.folder, "cookies.sqlite"))) found.push(profile);
  return found;
}

/** Firefox's expiry: seconds since 1970 in older versions, milliseconds in newer ones. */
export function firefoxExpiry(value: number | bigint): number {
  const raw = Number(value);
  if (!raw) return -1;
  return Math.round(raw > 1e11 ? raw / 1000 : raw);
}

interface Row { host: string; name: string; value: string; path: string; expiry: number | bigint; isSecure: number | bigint; isHttpOnly: number | bigint; sameSite: number | bigint }

/** Reads one site's cookies from a copy of a Firefox profile's `cookies.sqlite` (Firefox stores values in plain text). */
export async function readFirefoxCookies(profileFolder: string, site: string, now = Date.now() / 1000): Promise<ImportedCookie[]> {
  const { DatabaseSync } = await import("node:sqlite");
  const database = join(profileFolder, "cookies.sqlite");
  const folder = await mkdtemp(join(tmpdir(), "exp-cookies-"));
  try {
    const copy = join(folder, "cookies.sqlite");
    try {
      await copyFile(database, copy);
      for (const suffix of ["-wal", "-shm"]) await copyFile(database + suffix, copy + suffix).catch(() => {});
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") throw new ImportProblem("noSource", "That Firefox profile has no cookies.");
      throw new ImportProblem("locked", "Firefox's cookie file could not be read. Quit Firefox and try again.");
    }
    let db: InstanceType<typeof DatabaseSync>;
    try { db = new DatabaseSync(copy, { readOnly: true }); } catch { throw new ImportProblem("unreadable", "Firefox's cookie file could not be opened."); }
    try {
      const query = db.prepare("SELECT host, name, value, path, expiry, isSecure, isHttpOnly, sameSite FROM moz_cookies");
      query.setReadBigInts(true);
      const cookies: ImportedCookie[] = [];
      for (const row of query.all() as unknown as Row[]) {
        if (siteOf(row.host) !== site) continue;
        const expires = firefoxExpiry(row.expiry);
        if (expires !== -1 && expires < now) continue;
        const secure = Number(row.isSecure) === 1;
        // Firefox: 0 none, 1 lax, 2 strict.
        const sameSite = Number(row.sameSite) === 2 ? "Strict" : Number(row.sameSite) === 0 && secure ? "None" : "Lax";
        cookies.push({ name: row.name, value: row.value, domain: row.host, path: row.path || "/", expires, httpOnly: Number(row.isHttpOnly) === 1, secure, sameSite });
      }
      return cookies;
    } catch (error) {
      if (error instanceof ImportProblem) throw error;
      throw new ImportProblem("unreadable", "Firefox's cookies could not be read.");
    } finally { db.close(); }
  } finally { await rm(folder, { recursive: true, force: true }); }
}
