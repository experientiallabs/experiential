import { randomUUID } from "node:crypto";
import { mkdir, rename, unlink, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { CrewFeatureContext } from "./types.js";

/**
 * Shared by Crew's knowledge features (memory, files, board, meeting notes, skills): owner-only
 * atomic writes, secret redaction and the one team files folder.
 */

/** Writes text atomically (temporary file, then rename), readable only by the user; makes parent folders 0700. */
export async function writeTextAtomic(path: string, text: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  const temporary = `${path}.${randomUUID()}.tmp`;
  try {
    await writeFile(temporary, text, { mode: 0o600, flag: "wx" });
    await rename(temporary, path);
  } catch (error) {
    await unlink(temporary).catch(() => {});
    throw error;
  }
}

/** Writes bytes atomically and owner-only, like `writeTextAtomic`. */
export async function writeBytesAtomic(path: string, bytes: Uint8Array): Promise<void> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  const temporary = `${path}.${randomUUID()}.tmp`;
  try {
    await writeFile(temporary, bytes, { mode: 0o600, flag: "wx" });
    await rename(temporary, path);
  } catch (error) {
    await unlink(temporary).catch(() => {});
    throw error;
  }
}

const SECRET_PATTERNS: readonly RegExp[] = [
  /\bxpl[a-z]*_[A-Za-z0-9_-]{6,}/g,
  /\bsk-(?:[A-Za-z0-9]+-)*[A-Za-z0-9_-]{16,}/g,
  /\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}/g,
  /\bxox[abprs]-[A-Za-z0-9-]{10,}/g,
  /\bAKIA[0-9A-Z]{16}\b/g,
  /\bAIza[0-9A-Za-z_-]{30,}/g,
  /\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*/gi,
  /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g,
  /\b((?:password|passwd|pwd|secret|api[_-]?key|token)\s*[:=]\s*)("[^"]+"|'[^']+'|\S+)/gi,
];

/** Replaces anything shaped like a key, token, password or private key with "[redacted]". */
export function redactSecrets(text: string): string {
  let result = text;
  for (const pattern of SECRET_PATTERNS) {
    result = result.replace(pattern, (...match: string[]) => (match[1] && /[:=]\s*$/.test(match[1]) ? `${match[1]}[redacted]` : "[redacted]"));
  }
  return result;
}

/** The team files folder every bot can read: `<app data>/crew/files/team`. */
export function teamFilesDir(ctx: Pick<CrewFeatureContext, "dataDir">): string {
  return join(dirname(ctx.dataDir), "files", "team");
}

/** Today's date as YYYY-MM-DD in the user's own time zone. */
export function localDay(at: Date = new Date()): string {
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${at.getFullYear()}-${pad(at.getMonth() + 1)}-${pad(at.getDate())}`;
}
