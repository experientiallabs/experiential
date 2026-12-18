import type { CredentialEncryption } from "./credentials.js";

/** The slice of Electron's `safeStorage` the app uses. Tests replace these methods (tests/credentials.ts). */
export interface OsSafeStorage {
  isEncryptionAvailable(): boolean;
  getSelectedStorageBackend(): string;
  encryptString(value: string): Buffer;
  decryptString(value: Buffer): string;
}

/**
 * Every secret the app keeps on disk (sign-in, connectors, the vault, automation webhooks) is
 * encrypted through this one adapter over the operating system's store. The methods are looked up
 * on each call, so the test encryption tests install with `app.evaluate` covers every store, and a
 * headless run that has not installed it fails loudly (desktop-headless.ts) instead of prompting.
 */
export function osUsable(store: OsSafeStorage): boolean {
  // Pinned Electron 45: recheck before upgrading; the replacement async API does not expose Linux's backend.
  return store.isEncryptionAvailable() && (process.platform !== "linux" || !["basic_text", "unknown"].includes(store.getSelectedStorageBackend()));
}

export function osEncryption(store: OsSafeStorage): CredentialEncryption {
  return {
    available: async () => osUsable(store),
    encrypt: async (value) => store.encryptString(value),
    decrypt: async (value) => store.decryptString(value),
  };
}
