import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";

/** Fixture files in the local browsers' cookie formats, for tests (written into temp folders only). */
export interface FixtureCookie { domain: string; name: string; value: string; path?: string; expires: number; secure?: boolean; httpOnly?: boolean; sameSite?: 0 | 1 | 2 }

/** A Firefox folder with `profiles.ini` and one profile whose `cookies.sqlite` holds these cookies (expiry in seconds). */
export async function writeFirefoxProfile(root: string, profile: string, cookies: readonly FixtureCookie[]): Promise<string> {
  const folder = join(root, "Profiles", profile);
  await mkdir(folder, { recursive: true });
  await writeFile(join(root, "profiles.ini"), `[General]\nStartWithLastProfile=1\n\n[Profile0]\nName=default-release\nIsRelative=1\nPath=Profiles/${profile}\nDefault=1\n`);
  const db = new DatabaseSync(join(folder, "cookies.sqlite"));
  db.exec("CREATE TABLE moz_cookies (id INTEGER PRIMARY KEY, originAttributes TEXT NOT NULL DEFAULT '', name TEXT, value TEXT, host TEXT, path TEXT, expiry INTEGER, lastAccessed INTEGER, creationTime INTEGER, isSecure INTEGER, isHttpOnly INTEGER, inBrowserElement INTEGER DEFAULT 0, sameSite INTEGER DEFAULT 0, rawSameSite INTEGER DEFAULT 0, schemeMap INTEGER DEFAULT 0)");
  const insert = db.prepare("INSERT INTO moz_cookies (name, value, host, path, expiry, lastAccessed, creationTime, isSecure, isHttpOnly, sameSite) VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?, ?)");
  for (const cookie of cookies) insert.run(cookie.name, cookie.value, cookie.domain, cookie.path ?? "/", cookie.expires, cookie.secure ? 1 : 0, cookie.httpOnly ? 1 : 0, cookie.sameSite ?? 1);
  db.close();
  return folder;
}

/** Safari's `Cookies.binarycookies` holding these cookies (expiry in Unix seconds), in pages of up to two. */
export function binaryCookies(cookies: readonly FixtureCookie[]): Buffer {
  const record = (cookie: FixtureCookie) => {
    const strings = [cookie.domain, cookie.name, cookie.path ?? "/", cookie.value].map((text) => Buffer.from(`${text}\0`, "utf8"));
    const header = Buffer.alloc(56);
    let offset = 56;
    const offsets: number[] = [];
    for (const text of strings) { offsets.push(offset); offset += text.length; }
    header.writeUInt32LE(offset, 0);
    header.writeUInt32LE((cookie.secure ? 1 : 0) | (cookie.httpOnly ? 4 : 0), 8);
    offsets.forEach((value, index) => header.writeUInt32LE(value, 16 + index * 4));
    header.writeDoubleLE(cookie.expires - 978_307_200, 40);
    header.writeDoubleLE(0, 48);
    return Buffer.concat([header, ...strings]);
  };
  const pages: Buffer[] = [];
  for (let index = 0; index < cookies.length; index += 2) {
    const records = cookies.slice(index, index + 2).map(record);
    const head = Buffer.alloc(8 + records.length * 4 + 4);
    head.writeUInt32BE(0x100, 0);
    head.writeUInt32LE(records.length, 4);
    let at = head.length;
    records.forEach((entry, slot) => { head.writeUInt32LE(at, 8 + slot * 4); at += entry.length; });
    pages.push(Buffer.concat([head, ...records]));
  }
  const top = Buffer.alloc(8 + pages.length * 4);
  top.write("cook", 0, "latin1");
  top.writeUInt32BE(pages.length, 4);
  pages.forEach((page, index) => top.writeUInt32BE(page.length, 8 + index * 4));
  return Buffer.concat([top, ...pages, Buffer.alloc(8)]);
}
