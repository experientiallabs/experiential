import { createCipheriv, createDecipheriv, randomBytes, scrypt as scryptCallback, type ScryptOptions } from "node:crypto";
import { crc32, deflateRawSync, inflateRawSync } from "node:zlib";

/**
 * The backup file: a small header, then a zip archive, encrypted with AES-256-GCM when the user
 * gave a password (the key comes from scrypt over the password and a random salt).
 *
 * Header: "XCRWBAK" + format byte (1) + mode byte (0 plain, 1 encrypted), then for encrypted files
 * a 16-byte salt and a 12-byte nonce; the ciphertext ends with the 16-byte GCM tag.
 */
const MAGIC = Buffer.from("XCRWBAK1", "latin1");
const SCRYPT: ScryptOptions = { N: 1 << 15, r: 8, p: 1, maxmem: 96 * 1024 * 1024 };
/** One backup holds at most this much, uncompressed: the archive is built and read in memory. */
export const BACKUP_MAX_BYTES = 1536 * 1024 * 1024;
const MAX_ENTRIES = 200_000;

export interface ArchiveEntry { path: string; data: Buffer; mode?: number }

const scrypt = (password: string, salt: Buffer) => new Promise<Buffer>((resolve, reject) =>
  scryptCallback(password.normalize("NFC"), salt, 32, SCRYPT, (error, key) => error ? reject(error) : resolve(key)));

/** A safe relative path inside an archive: forward slashes, no empty, dot or dot-dot parts, no drive or root. */
export function archivePath(path: string): string {
  if (typeof path !== "string" || !path || path.length > 1024 || /[\\\0]/.test(path) || path.startsWith("/")) throw new Error(`The backup has an unsafe file name: ${JSON.stringify(path).slice(0, 120)}.`);
  const parts = path.split("/");
  if (parts.some((part) => !part || part === "." || part === "..")) throw new Error(`The backup has an unsafe file name: ${JSON.stringify(path).slice(0, 120)}.`);
  return path;
}

/** A zip archive (deflate, or stored when that is smaller) of these files. */
export function writeZip(entries: readonly ArchiveEntry[]): Buffer {
  const chunks: Buffer[] = [];
  const central: Buffer[] = [];
  let offset = 0;
  for (const entry of entries) {
    const name = Buffer.from(archivePath(entry.path), "utf8");
    const deflated = deflateRawSync(entry.data, { level: 6 });
    const stored = deflated.length >= entry.data.length;
    const body = stored ? entry.data : deflated;
    const crc = crc32(entry.data);
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0); local.writeUInt16LE(20, 4); local.writeUInt16LE(0x0800, 6); local.writeUInt16LE(stored ? 0 : 8, 8);
    local.writeUInt32LE(crc, 14); local.writeUInt32LE(body.length, 18); local.writeUInt32LE(entry.data.length, 22); local.writeUInt16LE(name.length, 26);
    const header = Buffer.alloc(46);
    header.writeUInt32LE(0x02014b50, 0); header.writeUInt16LE(0x0314, 4); header.writeUInt16LE(20, 6); header.writeUInt16LE(0x0800, 8); header.writeUInt16LE(stored ? 0 : 8, 10);
    header.writeUInt32LE(crc, 16); header.writeUInt32LE(body.length, 20); header.writeUInt32LE(entry.data.length, 24); header.writeUInt16LE(name.length, 28);
    header.writeUInt32LE(((entry.mode ?? 0o600) & 0o777 | 0o100000) << 16 >>> 0, 38); header.writeUInt32LE(offset, 42);
    if (offset > 0xffffffff || body.length > 0xffffffff) throw new Error("This profile is too large for one backup file.");
    chunks.push(local, name, body);
    central.push(header, name);
    offset += local.length + name.length + body.length;
  }
  const directory = Buffer.concat(central);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(entries.length, 8); end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(directory.length, 12); end.writeUInt32LE(offset, 16);
  if (entries.length > 0xffff) throw new Error("This profile has too many files for one backup file.");
  return Buffer.concat([...chunks, directory, end]);
}

/** Every file of a zip this module wrote, checked: names, sizes and checksums. Nothing is written. */
export function readZip(zip: Buffer): ArchiveEntry[] {
  const damaged = (why: string) => new Error(`This backup file is damaged (${why}).`);
  const endAt = zip.lastIndexOf(Buffer.from([0x50, 0x4b, 0x05, 0x06]));
  if (endAt < 0 || endAt + 22 > zip.length) throw damaged("no file list");
  const count = zip.readUInt16LE(endAt + 10);
  let at = zip.readUInt32LE(endAt + 16);
  if (count > MAX_ENTRIES) throw damaged("too many files");
  const entries: ArchiveEntry[] = [];
  const seen = new Set<string>();
  let total = 0;
  for (let index = 0; index < count; index += 1) {
    if (at + 46 > zip.length || zip.readUInt32LE(at) !== 0x02014b50) throw damaged("file list");
    const method = zip.readUInt16LE(at + 10);
    const crc = zip.readUInt32LE(at + 16);
    const compressed = zip.readUInt32LE(at + 20);
    const size = zip.readUInt32LE(at + 24);
    const nameLength = zip.readUInt16LE(at + 28);
    const extra = zip.readUInt16LE(at + 30) + zip.readUInt16LE(at + 32);
    const mode = (zip.readUInt32LE(at + 38) >>> 16) & 0o777;
    const local = zip.readUInt32LE(at + 42);
    const path = archivePath(zip.subarray(at + 46, at + 46 + nameLength).toString("utf8"));
    at += 46 + nameLength + extra;
    if (seen.has(path)) throw damaged(`${path} appears twice`);
    seen.add(path);
    if ((total += size) > BACKUP_MAX_BYTES) throw damaged("too large");
    if (local + 30 > zip.length || zip.readUInt32LE(local) !== 0x04034b50) throw damaged(path);
    const start = local + 30 + zip.readUInt16LE(local + 26) + zip.readUInt16LE(local + 28);
    const body = zip.subarray(start, start + compressed);
    if (body.length !== compressed) throw damaged(path);
    let data: Buffer;
    if (method === 0) data = Buffer.from(body);
    else if (method === 8) {
      try { data = inflateRawSync(body, { maxOutputLength: Math.max(size, 1) }); } catch { throw damaged(path); }
    } else throw damaged(`${path} uses an unknown compression`);
    if (data.length !== size || crc32(data) !== crc) throw damaged(path);
    entries.push({ path, data, mode: mode || 0o600 });
  }
  return entries;
}

/** The backup file's bytes: the zip, sealed with the password when there is one. */
export async function sealBackup(zip: Buffer, password: string | null): Promise<Buffer> {
  if (password === null) return Buffer.concat([MAGIC, Buffer.from([0]), zip]);
  const salt = randomBytes(16);
  const nonce = randomBytes(12);
  const cipher = createCipheriv("aes-256-gcm", await scrypt(password, salt), nonce);
  cipher.setAAD(MAGIC);
  return Buffer.concat([MAGIC, Buffer.from([1]), salt, nonce, cipher.update(zip), cipher.final(), cipher.getAuthTag()]);
}

/** Whether a backup file needs a password; throws when it is not a backup file at all. */
export function backupEncrypted(file: Buffer): boolean {
  if (file.length < MAGIC.length + 1 || !file.subarray(0, MAGIC.length).equals(MAGIC)) throw new Error("This is not an Exp Desktop Crew backup file.");
  const mode = file[MAGIC.length];
  if (mode !== 0 && mode !== 1) throw new Error("This backup was made by a newer version of Exp Desktop. Update the app to restore it.");
  return mode === 1;
}

/** The zip inside a backup file. A wrong password and a changed file both fail the GCM check. */
export async function openBackup(file: Buffer, password: string | null): Promise<Buffer> {
  if (!backupEncrypted(file)) return file.subarray(MAGIC.length + 1);
  if (!password) throw new Error("This backup is protected. Enter its password.");
  const start = MAGIC.length + 1;
  if (file.length < start + 16 + 12 + 16) throw new Error("This backup file is damaged (too short).");
  const salt = file.subarray(start, start + 16);
  const nonce = file.subarray(start + 16, start + 28);
  const decipher = createDecipheriv("aes-256-gcm", await scrypt(password, salt), nonce);
  decipher.setAAD(MAGIC);
  decipher.setAuthTag(file.subarray(file.length - 16));
  try { return Buffer.concat([decipher.update(file.subarray(start + 28, file.length - 16)), decipher.final()]); }
  catch { throw new Error("The password is wrong, or the backup file was changed."); }
}
