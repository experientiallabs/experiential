import { execFile } from "node:child_process";
import { createDecipheriv, pbkdf2Sync } from "node:crypto";
import { access, copyFile, mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { basename, join } from "node:path";
import type { ImportSource } from "./api.js";
import { firefoxProfiles, firefoxRoot, readFirefoxCookies, type FirefoxProfile } from "./cookie-firefox.js";
import { FULL_DISK_ACCESS, readSafariCookies, safariCookieFile, safariCookieFiles } from "./cookie-safari.js";
import { ImportProblem, type ImportedCookie } from "./cookie-types.js";
import { isGoogleSite, siteOf } from "./sites.js";
import { assertOsSecretsAllowed } from "../../../../../src/auth/os-secrets.js";

/** A Chromium-family browser on macOS: where it keeps profiles, and its keychain entry. */
export interface BrowserFamily { name: string; folder: string; service: string; account: string }

export function macBrowsers(home = homedir()): BrowserFamily[] {
  const support = join(home, "Library", "Application Support");
  return [
    { name: "Google Chrome", folder: join(support, "Google", "Chrome"), service: "Chrome Safe Storage", account: "Chrome" },
    { name: "Microsoft Edge", folder: join(support, "Microsoft Edge"), service: "Microsoft Edge Safe Storage", account: "Microsoft Edge" },
    { name: "Brave", folder: join(support, "BraveSoftware", "Brave-Browser"), service: "Brave Safe Storage", account: "Brave" },
    { name: "Chromium", folder: join(support, "Chromium"), service: "Chromium Safe Storage", account: "Chromium" },
  ];
}

export { ImportProblem, type ImportedCookie };

const exists = (path: string) => access(path).then(() => true, () => false);

/** The cookie database of a profile folder (newer Chrome keeps it under Network/). */
async function cookieFile(profileFolder: string): Promise<string | null> {
  for (const path of [join(profileFolder, "Network", "Cookies"), join(profileFolder, "Cookies")]) if (await exists(path)) return path;
  return null;
}

/** Where to look for local browsers. Each part is injectable so tests read only fixture folders. */
export interface SourceOptions {
  families?: readonly BrowserFamily[];
  /** Firefox's folder (with `profiles.ini`); null skips Firefox. */
  firefox?: string | null;
  /** Safari's cookie files, newest location first; empty skips Safari. */
  safari?: readonly string[];
  /** Folders the user picked in the system folder picker, by source id (`pick:<n>`). */
  picked?: ReadonlyMap<string, PickedFolder>;
}
/** A folder the user picked: a Firefox profile, or a folder with Safari's cookie file. */
export interface PickedFolder { kind: "firefox" | "safari"; folder: string }

const defaults = (options: SourceOptions) => ({
  families: options.families ?? (process.platform === "darwin" ? macBrowsers() : []),
  firefox: options.firefox === undefined ? firefoxRoot() : options.firefox,
  safari: options.safari ?? (process.platform === "darwin" ? safariCookieFiles() : []),
  picked: options.picked ?? new Map<string, PickedFolder>(),
});
const firefoxId = (profile: FirefoxProfile) => `firefox:${basename(profile.folder).replace(/[^A-Za-z0-9._-]/g, "").slice(0, 80)}`;

/** Lists the local browser profiles a sign-in can come from: Chromium-family, Firefox and Safari. */
export async function listSources(options: SourceOptions = {}): Promise<ImportSource[]> {
  const { families, firefox, safari, picked } = defaults(options);
  const sources: ImportSource[] = [];
  for (const [index, family] of families.entries()) {
    let names: Record<string, string> = {};
    try {
      const state = JSON.parse(await readFile(join(family.folder, "Local State"), "utf8")) as { profile?: { info_cache?: Record<string, { name?: string }> } };
      names = Object.fromEntries(Object.entries(state.profile?.info_cache ?? {}).map(([dir, info]) => [dir, info.name ?? dir]));
    } catch { continue; }
    for (const [dir, name] of Object.entries(names)) {
      if (!/^[A-Za-z0-9 _-]{1,64}$/.test(dir)) continue;
      if (await cookieFile(join(family.folder, dir))) sources.push({ id: `${index}:${dir}`, browser: family.name, profile: name });
    }
  }
  for (const profile of await firefoxProfiles(firefox)) sources.push({ id: firefoxId(profile), browser: "Firefox", profile: profile.name });
  // Safari is listed even without Full Disk Access, so choosing it explains how to allow it.
  const file = safari.length ? await safariCookieFile(safari) : null;
  if (file) sources.push({ id: "safari", browser: "Safari", profile: file.access === "denied" ? "Needs Full Disk Access" : "Default" });
  for (const [id, entry] of picked) sources.push({ id, browser: entry.kind === "firefox" ? "Firefox" : "Safari", profile: basename(entry.folder) });
  return sources;
}

/** What a folder the user picked holds: a Firefox profile or Safari's cookie file; null for neither. */
export async function pickedKind(folder: string): Promise<PickedFolder | null> {
  if (await exists(join(folder, "cookies.sqlite"))) return { kind: "firefox", folder };
  // Without Full Disk Access macOS refuses even a look at Safari's file; reading it then explains the fix.
  const safari = await stat(join(folder, "Cookies.binarycookies")).then(() => true, (error: NodeJS.ErrnoException) => error.code === "EPERM" || error.code === "EACCES");
  return safari ? { kind: "safari", folder } : null;
}

/** Reads the browser's cookie key from the macOS keychain (macOS asks the user first). */
export function keychainPassword(family: BrowserFamily): Promise<string> {
  return new Promise((resolve, reject) => {
    // Only ever reached from the person's own Import click; a test or headless run fails here instead of prompting.
    assertOsSecretsAllowed(`read ${family.name}'s cookie key from the keychain`);
    execFile("/usr/bin/security", ["find-generic-password", "-w", "-s", family.service, "-a", family.account], { timeout: 60_000 }, (error, stdout) => {
      if (error) reject(new ImportProblem("keyDenied", `The keychain did not give the app ${family.name}'s cookie key. Allow it when macOS asks.`));
      else resolve(stdout.trim());
    });
  });
}

/** Decrypts one `v10` cookie value (macOS Chromium: AES-128-CBC, key from PBKDF2 of the keychain password). */
export function decryptValue(encrypted: Uint8Array, key: Buffer, hashPrefix: boolean): string {
  const data = Buffer.from(encrypted);
  if (data.length === 0) return "";
  const prefix = data.subarray(0, 3).toString("latin1");
  if (prefix !== "v10") throw new ImportProblem("unreadable", "The browser stores these cookies in a format the app cannot read.");
  const decipher = createDecipheriv("aes-128-cbc", key, Buffer.alloc(16, 0x20));
  let plain = Buffer.concat([decipher.update(data.subarray(3)), decipher.final()]);
  // Since database version 24 each value starts with SHA-256 of its host.
  if (hashPrefix) plain = plain.subarray(32);
  return plain.toString("utf8");
}

export const cookieKey = (password: string): Buffer => pbkdf2Sync(password, "saltysalt", 1003, 16, "sha1");

/** Chromium's expiry (microseconds since 1601) as Unix seconds; -1 for a session cookie. */
export function chromiumExpiry(value: number | bigint): number {
  const micros = Number(value);
  if (!micros) return -1;
  return Math.round(micros / 1e6 - 11_644_473_600);
}

interface Row { host_key: string; name: string; value: string; encrypted_value: Uint8Array; path: string; expires_utc: number | bigint; is_secure: number | bigint; is_httponly: number | bigint; samesite: number | bigint }

/** Reads one site's cookies from a copy of a profile's cookie database. */
export async function readSiteCookies(database: string, site: string, password: string): Promise<ImportedCookie[]> {
  const { DatabaseSync } = await import("node:sqlite");
  const folder = await mkdtemp(join(tmpdir(), "exp-cookies-"));
  try {
    const copy = join(folder, "Cookies");
    try {
      await copyFile(database, copy);
      for (const suffix of ["-wal", "-shm"]) await copyFile(database + suffix, copy + suffix).catch(() => {});
    } catch { throw new ImportProblem("locked", "The browser's cookie file could not be read. Quit the browser and try again."); }
    let db: InstanceType<typeof DatabaseSync>;
    try { db = new DatabaseSync(copy, { readOnly: true }); } catch { throw new ImportProblem("unreadable", "The browser's cookie file could not be opened."); }
    try {
      const version = Number((db.prepare("SELECT value FROM meta WHERE key = 'version'").get() as { value?: string } | undefined)?.value ?? 0);
      const key = cookieKey(password);
      const query = db.prepare("SELECT host_key, name, value, encrypted_value, path, expires_utc, is_secure, is_httponly, samesite FROM cookies");
      // Expiry times (microseconds since 1601) are larger than a safe JavaScript number.
      query.setReadBigInts(true);
      const rows = query.all() as unknown as Row[];
      const now = Date.now() / 1000;
      const cookies: ImportedCookie[] = [];
      for (const row of rows) {
        if (siteOf(row.host_key) !== site) continue;
        const value = row.value || decryptValue(row.encrypted_value, key, version >= 24);
        const expires = chromiumExpiry(row.expires_utc);
        if (expires !== -1 && expires < now) continue;
        const sameSite = Number(row.samesite) === 2 ? "Strict" : Number(row.samesite) === 0 ? "None" : "Lax";
        const secure = Number(row.is_secure) === 1;
        // Chrome refuses SameSite=None without Secure; such a cookie falls back to Lax.
        cookies.push({ name: row.name, value, domain: row.host_key, path: row.path || "/", expires, httpOnly: Number(row.is_httponly) === 1, secure, sameSite: sameSite === "None" && !secure ? "Lax" : sameSite });
      }
      return cookies;
    } catch (error) {
      if (error instanceof ImportProblem) throw error;
      throw new ImportProblem("unreadable", "The browser's cookies could not be read.");
    } finally { db.close(); }
  } finally { await rm(folder, { recursive: true, force: true }); }
}

/** Copies one site's sign-in (its cookies) from a local browser profile. */
export async function importSiteCookies(sourceId: string, site: string, options: SourceOptions & { password?: (family: BrowserFamily) => Promise<string> } = {}): Promise<ImportedCookie[]> {
  if (isGoogleSite(site)) throw new ImportProblem("google", "Google sign-ins are never copied. Sign in to Google in the bot's browser instead.");
  const { families, firefox, safari, picked } = defaults(options);
  let browser: string;
  let cookies: ImportedCookie[];
  const chosen = picked.get(sourceId);
  if (chosen) {
    browser = chosen.kind === "firefox" ? "Firefox" : "Safari";
    cookies = chosen.kind === "firefox" ? await readFirefoxCookies(chosen.folder, site) : await readSafariCookies(join(chosen.folder, "Cookies.binarycookies"), site);
  } else if (sourceId.startsWith("firefox:")) {
    const profile = (await firefoxProfiles(firefox)).find((entry) => firefoxId(entry) === sourceId);
    if (!profile) throw new ImportProblem("noSource", "That Firefox profile is no longer there.");
    browser = "Firefox";
    cookies = await readFirefoxCookies(profile.folder, site);
  } else if (sourceId === "safari") {
    const file = safari.length ? await safariCookieFile(safari) : null;
    if (!file) throw new ImportProblem("noSource", "Safari's cookie file is no longer there.");
    if (file.access === "denied") throw new ImportProblem("permission", FULL_DISK_ACCESS);
    browser = "Safari";
    cookies = await readSafariCookies(file.path, site);
  } else {
    if (!families.length) throw new ImportProblem("unsupported", "Importing Chrome sign-ins works on macOS.");
    const match = /^(\d+):([A-Za-z0-9 _-]{1,64})$/.exec(sourceId);
    const family = match ? families[Number(match[1])] : undefined;
    const database = family ? await cookieFile(join(family.folder, match![2]!)) : null;
    if (!family || !database) throw new ImportProblem("noSource", "That browser profile is no longer there.");
    const password = await (options.password ?? keychainPassword)(family);
    browser = family.name;
    cookies = await readSiteCookies(database, site, password);
  }
  if (!cookies.length) throw new ImportProblem("nothingFound", `${browser} has no sign-in for ${site}.`);
  return cookies;
}
