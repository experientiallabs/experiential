import { readFile, rm } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { join } from "node:path";
import { connectorIds, type ConnectorId, type ConnectorSelection, type ConnectorStatus } from "../shared.js";
import { authorizeConnector, isSlackAccount, refreshGrant, SlackIdentityError, type Grant, type OpenSignIn } from "./connector-auth.js";
import { openConnectorSession, type ConnectorSession } from "./connector-tools.js";
import { saveEncrypted, type CredentialEncryption } from "./credentials.js";

interface Options {
  directory: string;
  encryption: CredentialEncryption;
  account: () => Promise<string | null>;
  clientIds: Partial<Record<ConnectorId, string>>;
  open: OpenSignIn;
  changed: () => void;
  fetch?: typeof fetch;
}
export function checkedConnector(id: unknown): ConnectorId {
  if (id !== "github" && id !== "slack") throw new Error("Unknown connector.");
  return id;
}
interface Pending { controller: AbortController; code?: string }
type Connection = Grant & { connectionId: string };
interface SavedConnector { clientId: string; connection?: Connection }
interface ConnectorLifetime { session: AbortController; authorization: AbortController }
const slackReconnect = "Reconnect Slack in Settings to verify your account and workspace.";
function expiresSoon(grant: Grant): boolean {
  return grant.expiresAt !== undefined && grant.expiresAt < Date.now() + 60_000;
}

export class DesktopConnectors {
  private pending = new Map<ConnectorId, Pending>();
  private lifetimes = new Map<ConnectorId, ConnectorLifetime>();
  private disconnecting = new Map<ConnectorId, Promise<void>>();
  private refreshing = new Map<string, Promise<Connection>>();
  constructor(private options: Options) {}
  private requireAvailable(id: ConnectorId) {
    if (this.disconnecting.has(id)) throw new Error("This connector is disconnecting. Wait for it to finish.");
  }
  private path(account: string, id: ConnectorId) { return join(this.options.directory, account, id + ".enc"); }
  private async read(account: string, id: ConnectorId): Promise<SavedConnector | null> {
    let bytes: Buffer;
    try { bytes = await readFile(this.path(account, id)); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return null; throw error; }
    if (!await this.options.encryption.available()) throw new Error("Unlock secure credential storage to use your connectors.");
    try {
      const grant = JSON.parse(await this.options.encryption.decrypt(bytes)) as Connection;
      if (typeof grant.clientId !== "string" || !grant.clientId) throw new Error();
      if (id === "slack" && !isSlackAccount(grant.slackAccount)) return { clientId: grant.clientId };
      if (!grant.accessToken || !grant.label || !grant.connectionId) throw new Error();
      return { clientId: grant.clientId, connection: grant };
    } catch { throw new Error("Could not unlock this connector. Disconnect it and sign in again."); }
  }
  async statuses(): Promise<ConnectorStatus[]> {
    const account = await this.options.account();
    return Promise.all(connectorIds.map(async id => {
      let saved: SavedConnector | null;
      try { saved = account ? await this.read(account, id) : null; }
      catch { return { id, configured: Boolean(this.options.clientIds[id]), problem: "Could not unlock this connection." }; }
      const pending = this.pending.get(id);
      return { id, configured: Boolean(this.options.clientIds[id] || saved?.clientId), label: saved?.connection?.label, connectionId: saved?.connection?.connectionId,
        ...(saved && !saved.connection ? { problem: slackReconnect } : {}), ...(pending ? { pending: { code: pending.code } } : {}) };
    }));
  }
  async connectedAccounts(): Promise<ConnectorSelection[]> {
    return (await this.statuses()).flatMap(({ id, connectionId }) => connectionId ? [{ id, connectionId }] : []);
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
      if (!account) throw new Error("Sign in to exp-code first.");
      const previous = await this.read(account, id);
      const clientId = override ?? previous?.clientId ?? this.options.clientIds[id];
      if (typeof clientId !== "string" || !/^[a-zA-Z0-9._-]{3,110}$/.test(clientId)) throw new Error("Enter the public app client ID.");
      if (!await this.options.encryption.available()) throw new Error("Unlock secure credential storage before connecting.");
      const grant = await authorizeConnector(id, clientId, this.options.open, code => { entry.code = code; this.options.changed(); }, signal, this.options.fetch);
      const connection = { ...grant, connectionId: randomUUID() };
      const session = await openConnectorSession(id, connection, async () => connection.accessToken, signal, this.options.fetch);
      try {
        if (await this.options.account() !== account) throw new Error("Your exp-code account changed. Connect again.");
        await saveEncrypted(this.path(account, id), this.options.encryption, connection, signal);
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
    this.lifetimes.get(id)?.session.abort();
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
  private refresh(account: string, id: ConnectorId, connectionId: string, lifetime: ConnectorLifetime): Promise<Connection> {
    const pending = this.refreshing.get(connectionId);
    if (pending) return pending;
    const signal = lifetime.session.signal;
    // Another session may already have rotated the refresh token saved on disk.
    const renewal = this.read(account, id).then(async stored => {
      signal.throwIfAborted();
      const saved = stored?.connection;
      if (stored && !saved) throw new SlackIdentityError(slackReconnect);
      if (!saved || saved.connectionId !== connectionId) throw new Error("This connection changed. Refresh connectors in the conversation menu.");
      if (!expiresSoon(saved)) return saved;
      const path = this.path(account, id);
      try {
        const renewed = { ...await refreshGrant(id, saved, signal, this.options.fetch), connectionId };
        await saveEncrypted(path, this.options.encryption, renewed, signal);
        return renewed;
      } catch (error) {
        if (error instanceof SlackIdentityError) {
          // Refuse new calls and pending approvals. Already dispatched sends still need their delivery result.
          lifetime.authorization.abort(error);
          // Slack consumed the previous refresh token. Retain only the public client ID for reconnect.
          try { await saveEncrypted(path, this.options.encryption, { clientId: saved.clientId }, signal); }
          finally { this.options.changed(); }
        }
        throw error;
      }
    }).finally(() => this.refreshing.delete(connectionId));
    this.refreshing.set(connectionId, renewal);
    return renewal;
  }
  async sessions(selected: unknown, signal: AbortSignal, unavailable?: (id: ConnectorId) => void): Promise<ConnectorSession[]> {
    if (!Array.isArray(selected) || selected.length > connectorIds.length) throw new Error("Invalid chat connector selection.");
    const choices: ConnectorSelection[] = selected.map(choice => {
      if (!choice || typeof choice.connectionId !== "string") throw new Error("Refresh connectors in the conversation menu.");
      return { id: checkedConnector(choice.id), connectionId: choice.connectionId };
    });
    if (new Set(choices.map(c => c.id)).size !== choices.length) throw new Error("Duplicate chat connector selection.");
    // Capture the lifetime before looking up the account so disconnect and account switches can cancel a starting run.
    const lifetimes = choices.filter(({ id }) => !this.disconnecting.has(id)).map(({ id, connectionId }) => {
      const lifetime = this.lifetimes.get(id) ?? { session: new AbortController(), authorization: new AbortController() };
      this.lifetimes.set(id, lifetime);
      return { id, connectionId, lifetime };
    });
    if (!lifetimes.length) return [];
    const account = await this.options.account();
    if (!account) throw new Error("Sign in to exp-code first.");
    const sessions = await Promise.all(lifetimes.map(async ({ id, connectionId, lifetime }) => {
      const active = AbortSignal.any([signal, lifetime.session.signal]);
      const authorized = AbortSignal.any([active, lifetime.authorization.signal]);
      try {
        authorized.throwIfAborted();
        const grant = (await this.read(account, id))?.connection;
        // Disconnected or replaced accounts immediately lose access to this chat.
        if (!grant || grant.connectionId !== connectionId) return null;
        let current = grant;
        const token = async () => {
          authorized.throwIfAborted();
          if (expiresSoon(current)) current = await this.refresh(account, id, connectionId, lifetime);
          authorized.throwIfAborted();
          return current.accessToken;
        };
        return await openConnectorSession(id, grant, token, active, this.options.fetch, lifetime.authorization.signal);
      } catch {
        if (!active.aborted) unavailable?.(id);
        return null;
      }
    }));
    const opened = sessions.filter(session => session !== null);
    if (signal.aborted) {
      await Promise.allSettled(opened.map(session => session.close()));
      signal.throwIfAborted();
    }
    return opened;
  }
}
