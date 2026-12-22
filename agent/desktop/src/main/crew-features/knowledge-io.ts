import { randomUUID } from "node:crypto";
import { mkdir, rename, unlink, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import type { CrewFeatureContext } from "./types.js";
import { redactText } from "../../redact.js";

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

/** Replaces anything shaped like a key, token, password or private key with "[redacted]" (the one redactor, `redact.ts`). */
export function redactSecrets(text: string): string {
  return redactText(text, { mask: "[redacted]" });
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
