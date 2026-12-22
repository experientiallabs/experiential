import { createHash } from "node:crypto";
import type { CapabilityChange, ServerCapabilities, ToolChanges } from "../connector-capabilities.js";
import { readdir, readFile, rm } from "node:fs/promises";
import { join } from "node:path";
import type { McpOAuthState } from "@earendil-works/pi-mcp/oauth";
import { CUSTOM_CONNECTOR_ID, directoryConnector } from "../connector-directory.js";
import type { ConnectorTransport, CustomServerSpec } from "../connector-spec.js";
import { builtinConnectorIds, type BuiltinConnectorId, type ConnectorId } from "../shared.js";
import { isSlackAccount, type Grant } from "./connector-auth.js";
import { saveEncrypted, type CredentialEncryption } from "./credentials.js";
import type { OAuthClient } from "./remote-connectors.js";
import { writeJson } from "./storage.js";

/**
 * How connectors live on disk: one encrypted file per account, `<id>.enc` for a connector's first
 * account and `<id>@<slot>.enc` for each added one, in a folder per exp-code sign-in. A custom
 * server's first file also holds its settings (address or command, headers, environment, limits).
 */
export function isBuiltin(id: string): id is BuiltinConnectorId { return (builtinConnectorIds as readonly string[]).includes(id); }
export const SLOT = /^[a-z0-9][a-z0-9-]{0,23}$/;

export type Connection = Grant & { connectionId: string; slot?: string };
/** A remote or command server's account. Settings fields are only on a custom server's first file. */
export interface RemoteRecord {
  kind: "remote";
  name: string;
  url?: string;
  label: string;
  connectionId: string;
  oauth?: McpOAuthState;
  slot?: string;
  transport?: ConnectorTransport;
  headers?: Record<string, string>;
  command?: string;
  args?: string[];
  env?: Record<string, string>;
  timeoutMs?: number;
  resultLimit?: number;
  /** A custom server is off until it passes a test, or after the person turns it off. */
  enabled?: boolean;
  /** A bot added it (the mcp_server tool): every connect checks its address is still public. The person's own edit clears it. */
  addedBy?: "bot";
  offByUser?: boolean;
  /** The server asked to sign in again: shown as signed out until the person reconnects. */
  signedOut?: boolean;
  offReason?: string;
  keysRefused?: { status: number; names: string[] };
  oauthClient?: OAuthClient;
  showAppsInChat?: boolean;
  /** The person marked a network server read-only; cleared when its address or command changes. */
  readOnlyByUser?: boolean;
  /** What an edit changed in what it runs, reaches or receives; it stays off until the person turns it on. */
  capabilityChange?: CapabilityChange[];
  /** What it ran, reached and received when it last passed a test the person started: edits are compared with this. */
  reviewed?: ServerCapabilities;
  preset?: string;
}
export type SavedConnector = { clientId: string; connection?: Connection; remote?: never } | { remote: RemoteRecord; clientId?: never; connection?: never };
export interface AccountFile { slot: string; saved: SavedConnector }

/** The spec a custom record describes, for testing and running it. */
export function specOf(record: RemoteRecord): CustomServerSpec {
  const transport = record.transport ?? "http";
  return transport === "stdio"
    ? { name: record.name, transport, command: record.command, args: record.args ?? [], env: record.env, timeoutMs: record.timeoutMs, resultLimit: record.resultLimit }
    : { name: record.name, transport, url: record.url, headers: record.headers, timeoutMs: record.timeoutMs, resultLimit: record.resultLimit };
}

/**
 * What an "Always allow" grant is bound to: the server's address or command and arguments, the
 * names (not values) of its headers and variables, its sign-in app, and the account. Changing any of
 * them asks again; a new key value under the same name does not.
 */
export function configHash(id: ConnectorId, slot: string, record?: RemoteRecord): string {
  const parts = record ? [record.transport ?? "http", record.url ?? "", record.command ?? "", record.args ?? [],
    Object.keys(record.env ?? {}).sort(), Object.keys(record.headers ?? {}).map(name => name.toLowerCase()).sort(), record.oauthClient?.clientId ?? ""] : [];
  return createHash("sha256").update(JSON.stringify([id, slot, ...parts])).digest("hex").slice(0, 32);
}

/** A label slug for an added account: "Work mail" becomes "work-mail". */
export function slotFor(label: string): string {
  const slug = label.toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 24).replace(/-+$/, "");
  return slug || "account";
}

export class ConnectorFiles {
  private cacheQueues = new Map<string, Promise<void>>();
  constructor(private directory: string, private encryption: CredentialEncryption) {}
  path(account: string, id: ConnectorId, slot = "") { return join(this.directory, account, slot ? `${id}@${slot}.enc` : `${id}.enc`); }

  async read(account: string, id: ConnectorId, slot = ""): Promise<SavedConnector | null> {
    let bytes: Buffer;
    try { bytes = await readFile(this.path(account, id, slot)); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return null; throw error; }
    if (!await this.encryption.available()) throw new Error("Unlock secure credential storage to use your connectors.");
    try {
      const value = JSON.parse(await this.encryption.decrypt(bytes)) as Connection | RemoteRecord;
      if ("kind" in value && value.kind === "remote") {
        const stdio = value.transport === "stdio";
        if (isBuiltin(id) || [value.name, value.label, value.connectionId, stdio ? value.command : value.url].some(field => typeof field !== "string" || !field)) throw new Error();
        return { remote: value };
      }
      const grant = value as Connection;
      if (!isBuiltin(id) || typeof grant.clientId !== "string" || !grant.clientId) throw new Error();
      if (id === "slack" && !isSlackAccount(grant.slackAccount)) return { clientId: grant.clientId };
      if (!grant.accessToken || !grant.label || !grant.connectionId) throw new Error();
      return { clientId: grant.clientId, connection: grant };
    } catch { throw new Error("Could not unlock this connector. Disconnect it and sign in again."); }
  }
  write(account: string, id: ConnectorId, slot: string, value: unknown, signal?: AbortSignal) {
    return saveEncrypted(this.path(account, id, slot), this.encryption, value, signal);
  }
  remove(account: string, id: ConnectorId, slot = "") { return rm(this.path(account, id, slot), { force: true }); }

  /** Every saved file of a sign-in: connector id and account slot. */
  async list(account: string): Promise<{ id: string; slot: string }[]> {
    let names: string[];
    try { names = await readdir(join(this.directory, account)); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return []; throw error; }
    return names.flatMap(name => {
      const match = /^([a-z0-9][a-z0-9-]{0,62})(?:@([a-z0-9][a-z0-9-]{0,23}))?\.enc$/.exec(name);
      return match ? [{ id: match[1]!, slot: match[2] ?? "" }] : [];
    }).sort((a, b) => a.id.localeCompare(b.id) || a.slot.localeCompare(b.slot));
  }
  /** Every account of one connector, first account first. Unreadable files are skipped. */
  async accounts(account: string, id: ConnectorId): Promise<AccountFile[]> {
    const slots = (await this.list(account)).filter(entry => entry.id === id).map(entry => entry.slot);
    const files = await Promise.all(slots.map(async slot => ({ slot, saved: await this.read(account, id, slot).catch(() => null) })));
    return files.filter((file): file is AccountFile => file.saved !== null);
  }
  /**
   * Removes files of connectors that no longer exist: directory entries that were retired and
   * added accounts whose connector's first file is gone. Returns the ids it dropped.
   */
  async dropRetired(account: string): Promise<string[]> {
    const files = await this.list(account);
    const firsts = new Set(files.filter(file => !file.slot).map(file => file.id));
    const retired = files.filter(file => !(isBuiltin(file.id) || directoryConnector(file.id) || CUSTOM_CONNECTOR_ID.test(file.id))
      || (file.slot && CUSTOM_CONNECTOR_ID.test(file.id) && !firsts.has(file.id)));
    await Promise.all(retired.map(file => this.remove(account, file.id, file.slot)));
    return [...new Set(retired.map(file => file.id))];
  }

  /** Tool counts and health of each connector: plain facts, no secrets. */
  async readCache(account: string): Promise<Record<string, CacheEntry>> {
    try { return JSON.parse(await readFile(join(this.directory, account, "connector-cache.json"), "utf8")) as Record<string, CacheEntry>; }
    catch { return {}; }
  }
  /**
   * Changes the cache under one in-process queue per sign-in: every writer reads the file, changes
   * its entry and writes it back (atomically, through a temporary file) before the next one reads,
   * so concurrent health checks and sessions never drop each other's entries.
   */
  updateCache(account: string, change: (cache: Record<string, CacheEntry>) => void): Promise<void> {
    const run = (this.cacheQueues.get(account) ?? Promise.resolve()).then(async () => {
      const cache = await this.readCache(account);
      change(cache);
      await writeJson(join(this.directory, account, "connector-cache.json"), cache).catch(() => {});
    });
    const tail = run.catch(() => {});
    this.cacheQueues.set(account, tail);
    void tail.then(() => { if (this.cacheQueues.get(account) === tail) this.cacheQueues.delete(account); });
    return run;
  }
}
export interface CacheEntry {
  toolCount?: number; checkedAt?: number; health?: string; tools?: string[];
  /** The tools at the last connection, name to digest, and how they changed from the one before. */
  toolDigests?: Record<string, string>;
  toolChanges?: ToolChanges;
}
