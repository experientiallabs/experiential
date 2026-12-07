import { randomUUID } from "node:crypto";
import { renameSync } from "node:fs";
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { parseCredentials, type SavedCredentials } from "../../../src/auth/credentials.js";

export interface CredentialEncryption {
  available(): Promise<boolean>;
  encrypt(value: string): Promise<Buffer>;
  decrypt(value: Buffer): Promise<string>;
}
export interface AccountBinding {
  origin: string;
  userId: string;
  orgId: string;
  sessionId: string;
  keyId: string;
}
export interface DesktopLogin extends SavedCredentials { binding?: AccountBinding }

/** Only encrypted bytes reach disk. Encryption keys belong to the operating system. */
export class DesktopCredentials {
  constructor(readonly path: string, private encryption: CredentialEncryption) {}
  async requireEncryption(): Promise<void> {
    if (!await this.encryption.available()) throw new Error("Secure credential storage is unavailable. Unlock your system key store and try again.");
  }
  async read(): Promise<DesktopLogin | null> {
    let encrypted: Buffer;
    try { encrypted = await readFile(this.path); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return null; throw new Error("The saved login cannot be read. Sign in again."); }
    await this.requireEncryption();
    try {
      const value = JSON.parse(await this.encryption.decrypt(encrypted));
      const credentials = parseCredentials(value);
      if (!credentials) throw new Error("Invalid saved login");
      const binding = value.binding as AccountBinding | undefined;
      if (!binding) return credentials;
      for (const field of ["origin", "userId", "orgId", "sessionId", "keyId"] as const) {
        if (typeof binding[field] !== "string" || !binding[field]) throw new Error("Invalid account binding");
      }
      return { ...credentials, binding };
    } catch { throw new Error("The saved login cannot be unlocked. Unlock your system key store or sign in again."); }
  }
  async clear(): Promise<void> { await rm(this.path, { force: true }); }
  async save(credentials: DesktopLogin, signal?: AbortSignal): Promise<string> {
    await this.requireEncryption();
    const encrypted = await this.encryption.encrypt(JSON.stringify(credentials));
    signal?.throwIfAborted();
    await mkdir(dirname(this.path), { recursive: true, mode: 0o700 });
    const temporary = `${this.path}.${randomUUID()}.tmp`;
    try {
      await writeFile(temporary, encrypted, { mode: 0o600, flag: "wx" });
      signal?.throwIfAborted();
      // This short atomic rename is the commit point. No asynchronous work follows it,
      // so cancellation cannot interleave between the final check and a completed save.
      renameSync(temporary, this.path);
    } catch (error) {
      await rm(temporary, { force: true }).catch(() => {});
      throw error;
    }
    return this.path;
  }
}
