import { readdir, readFile, rm } from "node:fs/promises";
import { randomBytes, randomUUID } from "node:crypto";
import { join } from "node:path";
import type { McpOAuthState, OAuthChallenge } from "@earendil-works/pi-mcp/oauth";
import { checkedConnectorName, checkedConnectorUrl, connectorDirectory, CUSTOM_CONNECTOR_ID, directoryConnector } from "../connector-directory.js";
import { builtinConnectorIds, MAX_CHAT_CONNECTORS, type BuiltinConnectorId, type ConnectorId, type ConnectorSelection, type ConnectorStatus } from "../shared.js";
import { authorizeConnector, isSlackAccount, refreshGrant, SlackIdentityError, type Grant, type OpenSignIn } from "./connector-auth.js";
import { openConnectorSession, type ConnectorSession } from "./connector-tools.js";
import { saveEncrypted, type CredentialEncryption } from "./credentials.js";
import { needsSignIn, openRemoteSession, RemoteOAuthStore, signInRemote, type RemoteServer } from "./remote-connectors.js";

interface Options {
  directory: string;
  encryption: CredentialEncryption;
  account: () => Promise<string | null>;
  clientIds: Partial<Record<BuiltinConnectorId, string>>;
  open: OpenSignIn;
  changed: () => void;
  fetch?: typeof fetch;
}
const builtins: Record<BuiltinConnectorId, { name: string; description: string }> = {
  github: { name: "GitHub", description: "Work on issues, commit code to branches, and open and review pull requests." },
  slack: { name: "Slack", description: "Read channels and DMs you authorize. Send messages as yourself." },
};
function isBuiltin(id: string): id is BuiltinConnectorId { return (builtinConnectorIds as readonly string[]).includes(id); }
export function checkedConnector(id: unknown): ConnectorId {
  if (typeof id !== "string" || !(isBuiltin(id) || directoryConnector(id) || CUSTOM_CONNECTOR_ID.test(id))) throw new Error("Unknown connector.");
  return id;
}
/** The display name of a connector id, for messages. */
export function connectorName(id: ConnectorId, saved?: { name?: string }): string {
  return isBuiltin(id) ? builtins[id].name : directoryConnector(id)?.name ?? saved?.name ?? "A connector";
}
interface Pending { controller: AbortController; code?: string; custom?: RemoteServer }
type Connection = Grant & { connectionId: string };
/** A signed-in remote MCP server. `oauth` is absent for servers that need no sign-in. */
interface RemoteConnection { kind: "remote"; name: string; url: string; label: string; connectionId: string; oauth?: McpOAuthState }
type SavedConnector = { clientId: string; connection?: Connection; remote?: never } | { remote: RemoteConnection; clientId?: never; connection?: never };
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
  /** One store per remote connection, so its refresh queue is shared by every chat using it. */
  private remoteLocks = new Map<string, RemoteOAuthStore>();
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
      const value = JSON.parse(await this.options.encryption.decrypt(bytes)) as Connection | RemoteConnection;
      if ("kind" in value && value.kind === "remote") {
        if (isBuiltin(id) || [value.name, value.url, value.label, value.connectionId].some(field => typeof field !== "string" || !field)) throw new Error();
        return { remote: value };
      }
      const grant = value as Connection;
      if (!isBuiltin(id) || typeof grant.clientId !== "string" || !grant.clientId) throw new Error();
      if (id === "slack" && !isSlackAccount(grant.slackAccount)) return { clientId: grant.clientId };
      if (!grant.accessToken || !grant.label || !grant.connectionId) throw new Error();
      return { clientId: grant.clientId, connection: grant };
    } catch { throw new Error("Could not unlock this connector. Disconnect it and sign in again."); }
  }
  /** Saved custom connector ids for an account, in creation order of their random ids (stable). */
  private async customIds(account: string): Promise<string[]> {
    let names: string[];
    try { names = await readdir(join(this.options.directory, account)); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return []; throw error; }
    return names.flatMap(name => name.endsWith(".enc") && CUSTOM_CONNECTOR_ID.test(name.slice(0, -4)) ? [name.slice(0, -4)] : []).sort();
  }
  private describe(id: ConnectorId, saved: SavedConnector | null, custom?: RemoteServer): Omit<ConnectorStatus, "configured" | "label" | "connectionId"> {
    if (isBuiltin(id)) return { id, kind: id, ...builtins[id] };
    const listed = directoryConnector(id);
    if (listed) return { id, kind: "remote", name: listed.name, description: listed.description, url: listed.url, category: listed.category };
    const remote = saved?.remote ?? custom;
    return { id, kind: "remote", custom: true, name: remote?.name ?? "Custom connector", description: "Custom MCP server", url: remote?.url };
  }
  async statuses(): Promise<ConnectorStatus[]> {
    const account = await this.options.account();
    const customs = account ? await this.customIds(account).catch(() => []) : [];
    const pendingCustoms = [...this.pending].flatMap(([id, entry]) => entry.custom && !customs.includes(id) ? [id] : []);
    const ids = [...builtinConnectorIds, ...connectorDirectory.map(item => item.id), ...customs, ...pendingCustoms];
    return Promise.all(ids.map(async (id): Promise<ConnectorStatus> => {
      const pending = this.pending.get(id);
      let saved: SavedConnector | null;
      try { saved = account ? await this.read(account, id) : null; }
      catch { return { ...this.describe(id, null, pending?.custom), configured: !isBuiltin(id) || Boolean(this.options.clientIds[id]), problem: "Could not unlock this connection." }; }
      const connection = saved?.connection ?? saved?.remote;
      return { ...this.describe(id, saved, pending?.custom), configured: !isBuiltin(id) || Boolean(this.options.clientIds[id] || saved?.clientId),
        label: connection?.label, connectionId: connection?.connectionId,
        ...(saved?.clientId && !saved.connection ? { problem: slackReconnect } : {}), ...(pending ? { pending: { code: pending.code } } : {}) };
    }));
  }
  /** The GitHub connector's access token (renewed when it is about to expire), or null when GitHub is not connected. */
  async githubToken(): Promise<string | null> {
    const account = await this.options.account();
    if (!account || this.disconnecting.has("github")) return null;
    const grant = (await this.read(account, "github").catch(() => null))?.connection;
    if (!grant) return null;
    if (!expiresSoon(grant)) return grant.accessToken;
    const lifetime = this.lifetimes.get("github") ?? { session: new AbortController(), authorization: new AbortController() };
    this.lifetimes.set("github", lifetime);
    try { return (await this.refresh(account, "github", grant.connectionId, lifetime)).accessToken; } catch { return null; }
  }
  async connectedAccounts(): Promise<ConnectorSelection[]> {
    return (await this.statuses()).flatMap(({ id, connectionId }) => connectionId ? [{ id, connectionId }] : []);
  }
  /** Adds a custom remote MCP server and signs in to it. Nothing is saved unless the connection works. */
  async addCustom(name: unknown, url: unknown): Promise<void> {
    const server = { id: "custom-" + randomBytes(8).toString("hex"), name: checkedConnectorName(name), url: checkedConnectorUrl(url) };
    const listed = connectorDirectory.find(item => checkedConnectorUrl(item.url) === server.url);
    if (listed) throw new Error(`${listed.name} is already in the directory. Connect it there.`);
    const account = await this.options.account();
    if (account) for (const id of await this.customIds(account)) {
      if ((await this.read(account, id).catch(() => null))?.remote?.url === server.url) throw new Error("You already added this server.");
    }
    await this.connect(server.id, undefined, server);
  }
  async connect(id: ConnectorId, override?: string, custom?: RemoteServer) {
    checkedConnector(id);
    this.requireAvailable(id);
    if (this.pending.has(id)) throw new Error("A sign-in is already in progress.");
    const entry: Pending = { controller: new AbortController(), custom };
    this.pending.set(id, entry);
    this.options.changed();
    const signal = AbortSignal.any([entry.controller.signal, AbortSignal.timeout(15 * 60_000)]);
    try {
      const account = await this.options.account();
      signal.throwIfAborted();
      if (!account) throw new Error("Sign in to exp-code first.");
      const previous = await this.read(account, id);
      if (!isBuiltin(id)) { await this.connectRemote(account, this.server(id, previous, custom), signal); return; }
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
  private server(id: ConnectorId, saved: SavedConnector | null, custom?: RemoteServer): RemoteServer {
    const listed = directoryConnector(id);
    if (listed) return { id, name: listed.name, url: listed.url };
    const remote = custom ?? saved?.remote;
    if (!remote) throw new Error("This connector was removed. Add it again.");
    return { id, name: remote.name, url: remote.url };
  }
  private async connectRemote(account: string, server: RemoteServer, signal: AbortSignal) {
    if (!await this.options.encryption.available()) throw new Error("Unlock secure credential storage before connecting.");
    const connection = { label: new URL(server.url).host, connectionId: randomUUID() };
    const store = RemoteOAuthStore.memory();
    let challenge: OAuthChallenge | undefined;
    let session: ConnectorSession;
    try { session = await openRemoteSession(server, connection, store, signal, this.options.fetch, signal, value => { challenge = value; }); }
    catch (error) {
      if (!needsSignIn(error)) throw error;
      await signInRemote(server, store, challenge, this.options.open, signal);
      session = await openRemoteSession(server, connection, store, signal, this.options.fetch);
    }
    try {
      if (await this.options.account() !== account) throw new Error("Your exp-code account changed. Connect again.");
      const saved: RemoteConnection = { kind: "remote", name: server.name, url: server.url, ...connection, oauth: await store.load() };
      await saveEncrypted(this.path(account, server.id), this.options.encryption, saved, signal);
      this.invalidate(server.id);
    } finally { await session.close().catch(() => {}); }
  }
  cancel(id: ConnectorId) { this.pending.get(checkedConnector(id))?.controller.abort(); }
  private invalidate(id: ConnectorId) {
    this.lifetimes.get(id)?.session.abort();
    this.lifetimes.delete(id);
  }
  async reset() {
    for (const entry of this.pending.values()) entry.controller.abort();
    for (const id of [...this.lifetimes.keys()]) this.invalidate(id);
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
  /** Remote OAuth state saved with the connection. A refresh never brings back a disconnected or replaced connection. */
  private remoteStore(account: string, id: ConnectorId, connectionId: string): RemoteOAuthStore {
    const store = new RemoteOAuthStore(async () => (await this.read(account, id))?.remote?.oauth, async state => {
      const saved = (await this.read(account, id))?.remote;
      if (saved?.connectionId !== connectionId) throw new Error("This connection changed. Refresh connectors in the conversation menu.");
      await saveEncrypted(this.path(account, id), this.options.encryption, { ...saved, oauth: state });
    });
    const shared = this.remoteLocks.get(connectionId);
    if (shared) return shared;
    this.remoteLocks.set(connectionId, store);
    return store;
  }
  private refresh(account: string, id: BuiltinConnectorId, connectionId: string, lifetime: ConnectorLifetime): Promise<Connection> {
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
  async sessions(selected: unknown, signal: AbortSignal, unavailable?: (name: string) => void): Promise<ConnectorSession[]> {
    if (!Array.isArray(selected) || selected.length > MAX_CHAT_CONNECTORS) throw new Error("Invalid chat connector selection.");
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
      let name = connectorName(id);
      try {
        authorized.throwIfAborted();
        const stored = await this.read(account, id);
        if (stored?.remote) {
          name = stored.remote.name;
          if (stored.remote.connectionId !== connectionId) return null;
          return await openRemoteSession(this.server(id, stored), stored.remote, this.remoteStore(account, id, connectionId), active, this.options.fetch, lifetime.authorization.signal);
        }
        const grant = stored?.connection;
        // Disconnected or replaced accounts immediately lose access to this chat.
        if (!grant || grant.connectionId !== connectionId || !isBuiltin(id)) return null;
        let current = grant;
        const token = async () => {
          authorized.throwIfAborted();
          if (expiresSoon(current)) current = await this.refresh(account, id, connectionId, lifetime);
          authorized.throwIfAborted();
          return current.accessToken;
        };
        return await openConnectorSession(id, grant, token, active, this.options.fetch, lifetime.authorization.signal);
      } catch {
        if (!active.aborted) unavailable?.(name);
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
