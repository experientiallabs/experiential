import { readFile, rm } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { join } from "node:path";
import { connectorIds, type ConnectorId, type ConnectorSelection, type ConnectorStatus } from "../shared.js";
import { authorizeConnector, refreshGrant, type Grant, type OpenSignIn } from "./connector-auth.js";
import { openConnectorSession, type ConfirmWrite, type ConnectorSession } from "./connector-tools.js";
import { saveEncrypted, type CredentialEncryption } from "./credentials.js";

interface Options {
  directory: string;
  encryption: CredentialEncryption;
  account: () => Promise<string | null>;
  clientIds: Partial<Record<ConnectorId, string>>;
  open: OpenSignIn;
  confirm: ConfirmWrite;
  changed: () => void;
  fetch?: typeof fetch;
}
export function checkedConnector(id: unknown): ConnectorId {
  if (id !== "github" && id !== "slack") throw new Error("Unknown connector.");
  return id;
}
interface Pending { controller: AbortController; code?: string }
type Connection = Grant & { connectionId: string };

export class DesktopConnectors {
  private pending = new Map<ConnectorId, Pending>();
  private lifetimes = new Map<ConnectorId, AbortController>();
  private disconnecting = new Map<ConnectorId, Promise<void>>();
  private refreshing = new Map<string, Promise<Connection>>();
  constructor(private options: Options) {}
  private requireAvailable(id: ConnectorId) {
    if (this.disconnecting.has(id)) throw new Error("This connector is disconnecting. Wait for it to finish.");
  }
  private path(account: string, id: ConnectorId) { return join(this.options.directory, account, id + ".enc"); }
  private async read(account: string, id: ConnectorId): Promise<Connection | null> {
    let bytes: Buffer;
    try { bytes = await readFile(this.path(account, id)); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return null; throw error; }
    if (!await this.options.encryption.available()) throw new Error("Unlock secure credential storage to use your connectors.");
    try {
      const grant = JSON.parse(await this.options.encryption.decrypt(bytes)) as Connection;
      if (!grant.accessToken || !grant.label || !grant.clientId || !grant.connectionId) throw new Error();
      return grant;
    } catch { throw new Error("Could not unlock this connector. Disconnect it and sign in again."); }
  }
  async statuses(): Promise<ConnectorStatus[]> {
    const account = await this.options.account();
    return Promise.all(connectorIds.map(async id => {
      let grant: Connection | null;
      try { grant = account ? await this.read(account, id) : null; }
      catch { return { id, configured: Boolean(this.options.clientIds[id]), problem: "Could not unlock this connection." }; }
      const pending = this.pending.get(id);
      return { id, configured: Boolean(this.options.clientIds[id] || grant?.clientId), label: grant?.label, connectionId: grant?.connectionId, ...(pending ? { pending: { code: pending.code } } : {}) };
    }));
  }
  async connect(id: ConnectorId, override?: string) {
    checkedConnector(id);
    this.requireAvailable(id);
    if (this.pending.has(id)) throw new Error("A sign-in is already in progress.");
    const entry: Pending = { controller: new AbortController() };
    this.pending.set(id, entry);
    this.options.changed();
    const signal = AbortSignal.any([entry.controller.signal, AbortSignal.timeout(15 * 60_000)]);
    try {
      const account = await this.options.account();
      signal.throwIfAborted();
      if (!account) throw new Error("Sign in to EXP Code first.");
      const previous = await this.read(account, id);
      const clientId = override ?? previous?.clientId ?? this.options.clientIds[id];
      if (typeof clientId !== "string" || !/^[a-zA-Z0-9._-]{3,110}$/.test(clientId)) throw new Error("Enter the public app client ID.");
      if (!await this.options.encryption.available()) throw new Error("Unlock secure credential storage before connecting.");
      const grant = await authorizeConnector(id, clientId, this.options.open, code => { entry.code = code; this.options.changed(); }, signal, this.options.fetch);
      const session = await openConnectorSession(id, grant.accessToken, grant.label, this.options.confirm, signal, this.options.fetch);
      try {
        if (await this.options.account() !== account) throw new Error("Your EXP Code account changed. Connect again.");
        await saveEncrypted(this.path(account, id), this.options.encryption, { ...grant, connectionId: randomUUID() }, signal);
        this.invalidate(id);
      } finally { await session.close().catch(() => {}); }
    } catch (error) {
      if (entry.controller.signal.aborted) return;
      throw error;
    } finally {
      if (this.pending.get(id) === entry) this.pending.delete(id);
      this.options.changed();
    }
  }
  cancel(id: ConnectorId) { this.pending.get(checkedConnector(id))?.controller.abort(); }
  private invalidate(id: ConnectorId) {
    this.lifetimes.get(id)?.abort();
    this.lifetimes.delete(id);
  }
  async reset() {
    for (const id of connectorIds) { this.cancel(id); this.invalidate(id); }
    await Promise.allSettled(this.disconnecting.values());
  }
  disconnect(id: ConnectorId): Promise<void> {
    checkedConnector(id);
    const existing = this.disconnecting.get(id);
    if (existing) return existing;
    this.cancel(id);
    this.invalidate(id);
    const removal = this.options.account()
      .then(account => account ? rm(this.path(account, id), { force: true }) : undefined)
      .finally(() => {
        this.disconnecting.delete(id);
        this.options.changed();
      });
    this.disconnecting.set(id, removal);
    return removal;
  }
  async sessions(selected: unknown, signal: AbortSignal): Promise<ConnectorSession[]> {
    if (!Array.isArray(selected) || selected.length > connectorIds.length) throw new Error("Invalid chat connector selection.");
    const choices: ConnectorSelection[] = selected.map(choice => {
      if (!choice || typeof choice.connectionId !== "string") throw new Error("Select this connection again in the chat.");
      return { id: checkedConnector(choice.id), connectionId: choice.connectionId };
    });
    if (new Set(choices.map(c => c.id)).size !== choices.length) throw new Error("Duplicate chat connector selection.");
    if (!choices.length) return [];
    // Capture the lifetime before looking up the account so disconnect and account switches can cancel a starting run.
    const lifetimes = choices.map(({ id, connectionId }) => {
      this.requireAvailable(id);
      const lifetime = this.lifetimes.get(id) ?? new AbortController();
      this.lifetimes.set(id, lifetime);
      return { id, connectionId, lifetime };
    });
    const account = await this.options.account();
    if (!account) throw new Error("Sign in to EXP Code first.");
    const opened: ConnectorSession[] = [];
    try {
      for (const { id, connectionId, lifetime } of lifetimes) {
        const active = AbortSignal.any([signal, lifetime.signal]);
        active.throwIfAborted();
        let grant = await this.read(account, id);
        if (!grant) throw new Error("Connect " + (id === "github" ? "GitHub" : "Slack") + " in Settings first.");
        if (grant.connectionId !== connectionId) throw new Error("This connection changed. Select it again in the chat.");
        if (grant.expiresAt !== undefined && grant.expiresAt < Date.now() + 60_000) {
          const path = this.path(account, id);
          let task = this.refreshing.get(connectionId);
          if (!task) {
            task = refreshGrant(id, grant, lifetime.signal, this.options.fetch).then(async tokens => {
              const renewed = { ...tokens, connectionId };
              await saveEncrypted(path, this.options.encryption, renewed, lifetime.signal);
              return renewed;
            }).finally(() => this.refreshing.delete(connectionId));
            this.refreshing.set(connectionId, task);
          }
          grant = await task;
        }
        active.throwIfAborted();
        opened.push(await openConnectorSession(id, grant.accessToken, grant.label, this.options.confirm, active, this.options.fetch));
      }
      signal.throwIfAborted();
      return opened;
    } catch (error) { await Promise.allSettled(opened.map(s => s.close())); throw error; }
  }
}
