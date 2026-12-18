import { execFile } from "node:child_process";
import { createDecipheriv, pbkdf2Sync } from "node:crypto";
import { access, copyFile, mkdtemp, readFile, rm } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import type { ImportFailure, ImportSource } from "./api.js";
import { isGoogleSite, siteOf } from "./sites.js";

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

/** A cookie in the shape Playwright's `addCookies` takes. */
export interface ImportedCookie {
  name: string; value: string; domain: string; path: string; expires: number;
  httpOnly: boolean; secure: boolean; sameSite: "Strict" | "Lax" | "None";
}

export class ImportProblem extends Error {
  constructor(readonly reason: ImportFailure, message: string) { super(message); }
}

const exists = (path: string) => access(path).then(() => true, () => false);

/** The cookie database of a profile folder (newer Chrome keeps it under Network/). */
async function cookieFile(profileFolder: string): Promise<string | null> {
  for (const path of [join(profileFolder, "Network", "Cookies"), join(profileFolder, "Cookies")]) if (await exists(path)) return path;
  return null;
}

/** Lists the profiles of the installed browsers that have a cookie database. */
export async function listSources(families: readonly BrowserFamily[] = process.platform === "darwin" ? macBrowsers() : []): Promise<ImportSource[]> {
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
  return sources;
}

/** Reads the browser's cookie key from the macOS keychain (macOS asks the user first). */
export function keychainPassword(family: BrowserFamily): Promise<string> {
  return new Promise((resolve, reject) => {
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
export async function importSiteCookies(sourceId: string, site: string, options: { families?: BrowserFamily[]; password?: (family: BrowserFamily) => Promise<string> } = {}): Promise<ImportedCookie[]> {
  if (isGoogleSite(site)) throw new ImportProblem("google", "Google sign-ins are never copied. Sign in to Google in the bot's browser instead.");
  const families = options.families ?? (process.platform === "darwin" ? macBrowsers() : []);
  if (!families.length) throw new ImportProblem("unsupported", "Importing sign-ins works on macOS.");
  const match = /^(\d+):([A-Za-z0-9 _-]{1,64})$/.exec(sourceId);
  const family = match ? families[Number(match[1])] : undefined;
  const database = family ? await cookieFile(join(family.folder, match![2]!)) : null;
  if (!family || !database) throw new ImportProblem("noSource", "That browser profile is no longer there.");
  const password = await (options.password ?? keychainPassword)(family);
  const cookies = await readSiteCookies(database, site, password);
  if (!cookies.length) throw new ImportProblem("nothingFound", `${family.name} has no sign-in for ${site}.`);
  return cookies;
}
