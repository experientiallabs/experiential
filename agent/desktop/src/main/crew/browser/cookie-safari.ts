import { open, readFile, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { ImportProblem, type ImportedCookie } from "./cookie-types.js";
import { siteOf } from "./sites.js";

/** Seconds between 1970 and 2001, Safari's epoch. */
const MAC_EPOCH = 978_307_200;

/** Safari's cookie files, newest location first (Safari runs sandboxed since macOS 10.14). */
export function safariCookieFiles(home = homedir()): string[] {
  return [join(home, "Library", "Containers", "com.apple.Safari", "Data", "Library", "Cookies", "Cookies.binarycookies"), join(home, "Library", "Cookies", "Cookies.binarycookies")];
}

/** What macOS answers when an app without Full Disk Access reads another app's container. */
export const FULL_DISK_ACCESS = "macOS keeps Safari's cookies private. Open System Settings > Privacy & Security > Full Disk Access, turn on this app, then quit and reopen it.";
const denied = (error: unknown) => ["EPERM", "EACCES"].includes((error as NodeJS.ErrnoException).code ?? "");

/** Which Safari cookie file is there: `found`, `denied` (Full Disk Access is off) or none. */
export async function safariCookieFile(files: readonly string[] = safariCookieFiles()): Promise<{ path: string; access: "found" | "denied" } | null> {
  for (const path of files) {
    try { await stat(path); }
    catch (error) { if (denied(error)) return { path, access: "denied" }; continue; }
    try { const handle = await open(path, "r"); await handle.close(); return { path, access: "found" }; }
    catch (error) { if (denied(error)) return { path, access: "denied" }; }
  }
  return null;
}

export interface BinaryCookie { domain: string; name: string; path: string; value: string; expires: number; secure: boolean; httpOnly: boolean }

/**
 * Parses Safari's `Cookies.binarycookies`: the magic `cook`, a big-endian page count and page sizes,
 * then pages (`00 00 01 00`, a little-endian cookie count and offsets), each cookie a little-endian
 * record: size, flags (1 secure, 4 HttpOnly), offsets of its domain, name, path and value strings,
 * and its expiry as seconds since 2001.
 */
export function parseBinaryCookies(file: Buffer): BinaryCookie[] {
  const fail = () => new ImportProblem("unreadable", "Safari's cookie file is in a format the app cannot read.");
  if (file.length < 8 || file.subarray(0, 4).toString("latin1") !== "cook") throw fail();
  const pages = file.readUInt32BE(4);
  if (pages > 100_000 || 8 + pages * 4 > file.length) throw fail();
  const cookies: BinaryCookie[] = [];
  let offset = 8 + pages * 4;
  for (let index = 0; index < pages; index++) {
    const size = file.readUInt32BE(8 + index * 4);
    if (offset + size > file.length || size < 12) throw fail();
    const page = file.subarray(offset, offset + size);
    offset += size;
    if (page.readUInt32BE(0) !== 0x100) throw fail();
    const count = page.readUInt32LE(4);
    if (8 + count * 4 > page.length) throw fail();
    for (let entry = 0; entry < count; entry++) {
      const start = page.readUInt32LE(8 + entry * 4);
      if (start + 56 > page.length) throw fail();
      const length = page.readUInt32LE(start);
      if (length < 56 || start + length > page.length) throw fail();
      const record = page.subarray(start, start + length);
      const text = (at: number) => {
        const from = record.readUInt32LE(at);
        if (from >= record.length) throw fail();
        const end = record.indexOf(0, from);
        return record.subarray(from, end === -1 ? record.length : end).toString("utf8");
      };
      const flags = record.readUInt32LE(8);
      const expiry = record.readDoubleLE(40);
      cookies.push({ domain: text(16), name: text(20), path: text(24) || "/", value: text(28), expires: expiry ? Math.round(expiry + MAC_EPOCH) : -1, secure: (flags & 1) === 1, httpOnly: (flags & 4) === 4 });
    }
  }
  return cookies;
}

/** Reads one site's cookies from Safari's cookie file. */
export async function readSafariCookies(path: string, site: string, now = Date.now() / 1000): Promise<ImportedCookie[]> {
  let file: Buffer;
  try { file = await readFile(path); }
  catch (error) {
    if (denied(error)) throw new ImportProblem("permission", FULL_DISK_ACCESS);
    throw new ImportProblem("noSource", "Safari's cookie file is no longer there.");
  }
  return parseBinaryCookies(file)
    .filter((cookie) => siteOf(cookie.domain) === site && (cookie.expires === -1 || cookie.expires >= now))
    // Safari's file keeps no SameSite value; Lax is what browsers assume for a cookie without one.
    .map((cookie) => ({ name: cookie.name, value: cookie.value, domain: cookie.domain, path: cookie.path, expires: cookie.expires, httpOnly: cookie.httpOnly, secure: cookie.secure, sameSite: "Lax" as const }));
}
