import { randomUUID } from "node:crypto";
import type { CredentialEncryption } from "../credentials.js";

/**
 * Secrets the user types on a secure card in a chat (`request_credential`). A minimal store until
 * the app has one vault for every feature: each secret is encrypted with the operating system's
 * credential encryption (the one the saved login uses) and kept in the assignments feature's own
 * folder. The model never sees a secret: it gets a handle (`credential:<id>`) that a connector
 * setting can name as `{{credential:<id>}}`, resolved in the app when the setting is saved.
 */
export interface StoredCredential { id: string; label: string; botId: string; createdAt: number; secret: string }
interface VaultFile { version: 1; credentials: StoredCredential[] }

export const CREDENTIAL_ID = /^[a-z][a-z0-9_-]{1,47}$/;
export const handleOf = (id: string) => `credential:${id}`;
const PLACEHOLDER = /\{\{credential:([a-z][a-z0-9_-]{1,47})\}\}/g;

export interface VaultHost {
  read(): Promise<VaultFile | null>;
  write(value: VaultFile): Promise<void>;
  encryption: CredentialEncryption;
  now(): number;
}

/** A credential request waiting for the user, as the chat's secure card shows it. */
export interface CredentialRequest {
  requestId: string;
  conversationId: string;
  credentialId: string;
  label: string;
  reason: string;
  placeholder: string;
  botName: string;
}

export class CredentialVault {
  private pending = new Map<string, { request: CredentialRequest; botId: string; resolve(handle: string): void; reject(error: Error): void }>();
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly host: VaultHost, private readonly changed: (conversationId: string) => void) {}

  private async file(): Promise<VaultFile> {
    return await this.host.read() ?? { version: 1, credentials: [] };
  }

  /** Saved credentials, without their secrets. */
  async list(): Promise<Omit<StoredCredential, "secret">[]> {
    return (await this.file()).credentials.map(({ secret: _secret, ...rest }) => rest);
  }

  async has(id: string): Promise<boolean> {
    return (await this.file()).credentials.some((entry) => entry.id === id);
  }

  /** Opens a secure card in the chat; resolves with the handle once the user saves the secret. */
  ask(request: Omit<CredentialRequest, "requestId">, botId: string, signal: AbortSignal): Promise<string> {
    if (!CREDENTIAL_ID.test(request.credentialId)) throw new Error("credential_id is 2 to 48 lowercase letters, digits, underscores or hyphens, starting with a letter.");
    const requestId = randomUUID();
    return new Promise<string>((resolve, reject) => {
      const done = () => { this.pending.delete(requestId); signal.removeEventListener("abort", aborted); this.changed(request.conversationId); };
      const aborted = () => { done(); reject(new Error("The credential request was cancelled.")); };
      this.pending.set(requestId, {
        request: { ...request, requestId }, botId,
        resolve: (handle) => { done(); resolve(handle); },
        reject: (error) => { done(); reject(error); },
      });
      signal.addEventListener("abort", aborted, { once: true });
      this.changed(request.conversationId);
    });
  }

  requests(conversationId: string): CredentialRequest[] {
    return [...this.pending.values()].filter((entry) => entry.request.conversationId === conversationId).map((entry) => entry.request);
  }

  /** The user typed the secret on the card. It is encrypted and saved; the bot gets only the handle. */
  async submit(requestId: string, secret: unknown): Promise<void> {
    const entry = this.pending.get(requestId);
    if (!entry) throw new Error("This request is no longer waiting.");
    if (typeof secret !== "string" || !secret.trim()) throw new Error("Type the secret first.");
    if (secret.length > 16_384) throw new Error("This secret is too long.");
    if (!await this.host.encryption.available()) throw new Error("Secure credential storage is unavailable. Unlock your system key store and try again.");
    const encrypted = (await this.host.encryption.encrypt(secret.trim())).toString("base64");
    const save = this.writing.then(async () => {
      const file = await this.file();
      const next: StoredCredential = { id: entry.request.credentialId, label: entry.request.label, botId: entry.botId, createdAt: this.host.now(), secret: encrypted };
      await this.host.write({ version: 1, credentials: [...file.credentials.filter((saved) => saved.id !== next.id), next] });
    });
    this.writing = save.catch(() => {});
    await save;
    entry.resolve(handleOf(entry.request.credentialId));
  }

  decline(requestId: string): void {
    this.pending.get(requestId)?.reject(new Error("The user declined to enter this credential."));
  }

  /** Replaces every `{{credential:<id>}}` in a setting with its secret. Unknown handles fail loudly. */
  async resolve(value: string): Promise<string> {
    const ids = [...value.matchAll(PLACEHOLDER)].map((match) => match[1]!);
    if (!ids.length) return value;
    const file = await this.file();
    const secrets = new Map<string, string>();
    for (const id of ids) {
      const saved = file.credentials.find((entry) => entry.id === id);
      if (!saved) throw new Error(`No saved credential "${id}". Ask for it with request_credential first.`);
      secrets.set(id, await this.host.encryption.decrypt(Buffer.from(saved.secret, "base64")));
    }
    return value.replace(PLACEHOLDER, (_match, id: string) => secrets.get(id)!);
  }
}
