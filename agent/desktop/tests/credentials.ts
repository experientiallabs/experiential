import { expect, type ElectronApplication } from "@playwright/test";
import { createCipheriv, createDecipheriv, randomBytes } from "node:crypto";
import { readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { SavedCredentials } from "../../src/auth/credentials.js";
import type { DesktopLogin } from "../src/main/credentials.js";
import { localChatPage, testAccount } from "./platform.js";

// Test-only encryption. Production always uses Electron's operating-system provider.
const key = randomBytes(32);
export function encryptTestCredentials(credentials: SavedCredentials, origin?: string): Buffer {
  const nonce = randomBytes(12); const cipher = createCipheriv("aes-256-gcm", key, nonce);
  const binding = origin ? { origin, userId: testAccount.userId, orgId: testAccount.organization!.id, sessionId: testAccount.sessionId, keyId: "fixture-key" } : undefined;
  const encrypted = Buffer.concat([cipher.update(JSON.stringify({ ...credentials, binding })), cipher.final()]);
  return Buffer.concat([nonce, cipher.getAuthTag(), encrypted]);
}
export function decryptTestCredentials(value: Buffer): DesktopLogin {
  const cipher = createDecipheriv("aes-256-gcm", key, value.subarray(0, 12));
  cipher.setAuthTag(value.subarray(12, 28));
  return JSON.parse(Buffer.concat([cipher.update(value.subarray(28)), cipher.final()]).toString());
}
/** Hold the ciphertext until the test provider is installed, without touching a user's key store. */
export async function holdTestCredentials(root: string): Promise<Buffer | null> {
  const path = join(root, "app/login.enc");
  const saved = await readFile(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return null; throw error; });
  if (saved) await rm(path);
  return saved;
}
export async function installTestEncryption(application: ElectronApplication, root: string, saved: Buffer | null = null): Promise<void> {
  await application.evaluate(({ safeStorage }, keyHex) => {
    const crypto = process.getBuiltinModule("node:crypto");
    const key = Buffer.from(keyHex, "hex");
    safeStorage.isAsyncEncryptionAvailable = async () => true;
    safeStorage.isEncryptionAvailable = () => true;
    safeStorage.getSelectedStorageBackend = () => "gnome_libsecret";
    safeStorage.encryptString = (value) => {
      const nonce = crypto.randomBytes(12); const cipher = crypto.createCipheriv("aes-256-gcm", key, nonce);
      const encrypted = Buffer.concat([cipher.update(value), cipher.final()]);
      return Buffer.concat([nonce, cipher.getAuthTag(), encrypted]);
    };
    safeStorage.decryptString = (value) => {
      const cipher = crypto.createDecipheriv("aes-256-gcm", key, value.subarray(0, 12));
      cipher.setAuthTag(value.subarray(12, 28));
      return Buffer.concat([cipher.update(value.subarray(28)), cipher.final()]).toString();
    };
    safeStorage.encryptStringAsync = async (value) => safeStorage.encryptString(value);
    safeStorage.decryptStringAsync = async (value) => ({ result: safeStorage.decryptString(value), shouldReEncrypt: false });
  }, key.toString("hex"));
  const page = await localChatPage(application);
  await expect(page.getByRole("button", { name: /^(Sign in with Experiential|Connect Chat(?: to .+)?)$/ })).toBeEnabled();
  if (saved) await expect(page.getByRole("button", { name: /^Connect Chat(?: to .+)?$/ })).toBeEnabled();
  if (saved) await writeFile(join(root, "app/login.enc"), saved, { mode: 0o600 });
}
