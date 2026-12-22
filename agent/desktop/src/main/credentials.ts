import { createHash, randomUUID } from "node:crypto";
import { renameSync } from "node:fs";
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { parseCredentials, type SavedCredentials } from "../../../src/auth/credentials.js";

export interface CredentialEncryption {
  available(): Promise<boolean>;
  encrypt(value: string): Promise<Buffer>;
  decrypt(value: Buffer): Promise<string>;
}

/** Only encrypted bytes reach disk. Encryption keys belong to the operating system. */
export class DesktopCredentials {
  constructor(readonly path: string, private encryption: CredentialEncryption) {}
  private async requireEncryption(): Promise<void> {
    if (!await this.encryption.available()) throw new Error("Secure credential storage is unavailable. Unlock your system key store and try again.");
  }
  async read(): Promise<(SavedCredentials & { catalogId: string }) | null> {
    let encrypted: Buffer;
    try { encrypted = await readFile(this.path); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return null; throw new Error("The saved login cannot be read. Sign in again."); }
    await this.requireEncryption();
    try {
      const credentials = parseCredentials(JSON.parse(await this.encryption.decrypt(encrypted)));
      if (!credentials) throw new Error("Invalid saved login");
      // Identify the current encrypted sign-in's model cache and connector grants on disk.
      return { ...credentials, catalogId: createHash("sha256").update(encrypted).digest("hex") };
    } catch { throw new Error("The saved login cannot be unlocked. Unlock your system key store or sign in again."); }
  }
  /** Signs out: removes the saved login. Nothing else on disk changes. */
  async clear(): Promise<void> {
    await rm(this.path, { force: true });
  }
  async save(credentials: SavedCredentials, signal?: AbortSignal): Promise<string> {
    return saveEncrypted(this.path, this.encryption, credentials, signal);
  }
}

export async function saveEncrypted(path: string, encryption: CredentialEncryption, value: unknown, signal?: AbortSignal): Promise<string> {
  if (!await encryption.available()) throw new Error("Secure credential storage is unavailable. Unlock your system key store and try again.");
  const encrypted = await encryption.encrypt(JSON.stringify(value));
  signal?.throwIfAborted();
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  const temporary = `${path}.${randomUUID()}.tmp`;
  try {
    await writeFile(temporary, encrypted, { mode: 0o600, flag: "wx" });
    signal?.throwIfAborted();
    // A synchronous rename commits the write before a cancellation can interleave.
    renameSync(temporary, path);
  } catch (error) {
    await rm(temporary, { force: true }).catch(() => {});
    throw error;
  }
  return path;
}
