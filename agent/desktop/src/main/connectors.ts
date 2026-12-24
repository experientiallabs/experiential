import { randomBytes, randomUUID } from "node:crypto";
import type { OAuthChallenge } from "@earendil-works/pi-mcp/oauth";
import { checkedConnectorName, checkedConnectorUrl, connectorDirectory, CUSTOM_CONNECTOR_ID, directoryConnector } from "../connector-directory.js";
import { CALL_TIMEOUT, checkedServerSpec, RESULT_LIMIT, serverWhere, type CustomServerSpec } from "../connector-spec.js";
import { liftSecretArgs } from "./connector-args.js";
import { builtinConnectorIds, MAX_CHAT_CONNECTORS, type BuiltinConnectorId, type ConnectorAccount, type ConnectorId, type ConnectorSelection, type ConnectorStatus } from "../shared.js";
import { authorizeConnector, refreshGrant, SlackIdentityError, type Grant, type OpenSignIn } from "./connector-auth.js";
import { configHash, ConnectorFiles, isBuiltin, slotFor, specOf, type CacheEntry, type Connection, type RemoteRecord, type SavedConnector } from "./connector-store.js";
import { openConnectorSession, type ConnectorSession } from "./connector-tools.js";
import type { CredentialEncryption } from "./credentials.js";
import { PublicAddressError, type Lookup } from "./crew/public-address.js";
import { KeysRefusedError, needsSignIn, openRemoteSession, RemoteOAuthStore, revokeRemote, signInRemote, type OAuthClient, type RemoteServer } from "./remote-connectors.js";
import { openStdioSession, probeStdio } from "./stdio-connectors.js";
import { toolDigests } from "./connector-session.js";
import { capabilityDelta, serverCapabilities, toolChanges } from "../connector-capabilities.js";

interface Options {
  directory: string;
  encryption: CredentialEncryption;
  account: () => Promise<string | null>;
  clientIds: Partial<Record<BuiltinConnectorId, string>>;
  open: OpenSignIn;
  changed: () => void;
  fetch?: typeof fetch;
  /** Resolves a bot-added server's name for the public-address check on every connect; the system's DNS when absent. */
  lookup?: Lookup;
  /** N-614: the app's connector call time limit (Crew's setting); a custom server's own limit wins. Absent: each connector's default. */
  callTimeoutMs?: () => number | undefined;
}
const builtins: Record<BuiltinConnectorId, { name: string; description: string }> = {
  github: { name: "GitHub", description: "Work on issues, commit code to branches, and open and review pull requests." },
  slack: { name: "Slack", description: "Read channels and DMs you authorize. Send messages as yourself." },
};
export function checkedConnector(id: unknown): ConnectorId {
  if (typeof id !== "string" || !(isBuiltin(id) || directoryConnector(id) || CUSTOM_CONNECTOR_ID.test(id))) throw new Error("Unknown connector.");
  return id;
}
/** The display name of a connector id, for messages. */
export function connectorName(id: ConnectorId, saved?: { name?: string }): string {
  return isBuiltin(id) ? builtins[id].name : directoryConnector(id)?.name ?? saved?.name ?? "A connector";
}
interface Pending { controller: AbortController; code?: string; url?: string; custom?: RemoteRecord; paste?: (url: string) => void }
interface ConnectorLifetime { session: AbortController; authorization: AbortController }
type TestResult = { ok: true; toolCount: number; oauth?: RemoteRecord["oauth"] } | { ok: false; reason: string; keysRefused?: RemoteRecord["keysRefused"] };
const slackReconnect = "Reconnect Slack in Settings to verify your account and workspace.";
const HEALTH_FAILED_MS = 30 * 60_000;
const HEALTH_ALL_MS = 6 * 60 * 60_000;
function expiresSoon(grant: Grant): boolean {
  return grant.expiresAt !== undefined && grant.expiresAt < Date.now() + 60_000;
}
function checkedLabel(value: unknown): string {
  const label = typeof value === "string" ? value.replace(/[\p{Cc}\p{Cf}]/gu, " ").replace(/\s+/g, " ").trim() : "";
  if (!label || label.length > 40) throw new Error("Give the account a label of up to 40 characters, such as work or personal.");
  return label;
}

export class DesktopConnectors {
  private pending = new Map<ConnectorId, Pending>();
  /** Session lifetimes per account (connector id, then connection id), so signing one account out ends only its sessions. */
  private lifetimes = new Map<ConnectorId, Map<string, ConnectorLifetime>>();
  private disconnecting = new Map<ConnectorId, Promise<void>>();
  private refreshing = new Map<string, Promise<Connection>>();
  /** One store per remote connection, so its refresh queue is shared by every chat using it. */
  private remoteLocks = new Map<string, RemoteOAuthStore>();
  private cleaned = new Set<string>();
  /** The last sign-in of a connector that did not finish, until the next try. */
  private failed = new Map<ConnectorId, "declined" | "failed">();
  private readonly files: ConnectorFiles;
  constructor(private options: Options) { this.files = new ConnectorFiles(options.directory, options.encryption); }
  private requireAvailable(id: ConnectorId) {
    if (this.disconnecting.has(id)) throw new Error("This connector is disconnecting. Wait for it to finish.");
  }
  private async signedIn(): Promise<string> {
    const account = await this.options.account();
    if (!account) throw new Error("Sign in to Exp Desktop first.");
    return account;
  }
  /** The GitHub connector's access token (renewed when it is about to expire), or null when GitHub is not connected. */
  async githubToken(): Promise<string | null> {
    const account = await this.options.account();
    if (!account || this.disconnecting.has("github")) return null;
    // The first GitHub account (the primary slot) signs GitHub calls the window starts.
    const grant = (await this.files.read(account, "github").catch(() => null))?.connection;
    if (!grant) return null;
    if (!expiresSoon(grant)) return grant.accessToken;
    try { return (await this.refresh(account, "github", "", grant.connectionId, this.lifetimeOf("github", grant.connectionId))).accessToken; } catch { return null; }
  }
  private async customRecord(account: string, id: ConnectorId): Promise<RemoteRecord> {
    const record = CUSTOM_CONNECTOR_ID.test(id) ? (await this.files.read(account, id))?.remote : undefined;
    if (!record) throw new Error("This server was removed. Add it again.");
    return record;
  }
  /** The open sign-in page is remembered so the person can open it again. */
  private opener(entry: Pending): OpenSignIn {
    return async url => { entry.url = url; this.options.changed(); await this.options.open(url); };
  }
  private begin(id: ConnectorId, custom?: RemoteRecord): Pending {
    this.requireAvailable(id);
    if (this.pending.has(id)) throw new Error("A sign-in is already in progress.");
    const entry: Pending = { controller: new AbortController(), custom };
    this.failed.delete(id);
    this.pending.set(id, entry);
    this.options.changed();
    return entry;
  }
  private end(id: ConnectorId, entry: Pending) {
    if (this.pending.get(id) === entry) this.pending.delete(id);
    this.options.changed();
  }

  // Statuses -----------------------------------------------------------------------------------

  private describe(id: ConnectorId, record?: RemoteRecord): Omit<ConnectorStatus, "configured" | "label" | "connectionId"> {
    if (isBuiltin(id)) return { id, kind: id, ...builtins[id] };
    const listed = directoryConnector(id);
    if (listed) return { id, kind: "remote", name: listed.name, description: listed.description, url: listed.url, category: listed.category };
    const where = record ? serverWhere(specOf(record)) : "";
    return { id, kind: "remote", custom: true, name: record?.name ?? "Custom connector", description: record?.transport === "stdio" ? `Runs ${where} on this computer` : "Custom MCP server", url: record?.url };
  }
  async statuses(): Promise<ConnectorStatus[]> {
    const account = await this.options.account();
    if (account && !this.cleaned.has(account)) {
      this.cleaned.add(account);
      await this.files.dropRetired(account).catch(() => []);
    }
    const files = account ? await this.files.list(account).catch(() => []) : [];
    const cache = account ? await this.files.readCache(account) : {};
    const customs = [...new Set(files.filter(file => CUSTOM_CONNECTOR_ID.test(file.id) && !file.slot).map(file => file.id))];
    const pendingCustoms = [...this.pending].flatMap(([id, entry]) => entry.custom && !customs.includes(id) ? [id] : []);
    const ids = [...builtinConnectorIds, ...connectorDirectory.map(item => item.id), ...customs, ...pendingCustoms];
    return Promise.all(ids.map(id => this.status(id, account, cache[id], files.filter(file => file.id === id && file.slot).map(file => file.slot))));
  }
  private async status(id: ConnectorId, account: string | null, cache: CacheEntry | undefined, slots: string[]): Promise<ConnectorStatus> {
    const pending = this.pending.get(id);
    const pendingView = pending ? { pending: { code: pending.code, url: pending.url } } : {};
    let saved: SavedConnector | null;
    try { saved = account ? await this.files.read(account, id) : null; }
    catch { return { ...this.describe(id, pending?.custom), configured: !isBuiltin(id) || Boolean(this.options.clientIds[id as BuiltinConnectorId]), problem: "Could not unlock this connection.", ...pendingView }; }
    const record = saved?.remote ?? pending?.custom;
    const custom = CUSTOM_CONNECTOR_ID.test(id);
    const extras = account ? await Promise.all(slots.map(async slot => ({ slot, saved: await this.files.read(account, id, slot).catch(() => null) }))) : [];
    const off = custom && record?.enabled === false;
    const accounts: ConnectorAccount[] = off ? [] : [{ slot: "", saved }, ...extras].flatMap(({ slot, saved: file }) => {
      const connection = file?.connection ?? file?.remote;
      if (!connection) return [];
      const signedOut = file?.remote?.signedOut ? { signedOut: true as const } : {};
      return [{ connectionId: connection.connectionId, label: connection.label, slot, ...signedOut }];
    });
    const first = accounts.find(entry => !entry.signedOut);
    const status: ConnectorStatus = {
      ...this.describe(id, record),
      configured: !isBuiltin(id) || Boolean(this.options.clientIds[id] || saved?.clientId),
      label: first?.label, connectionId: first?.connectionId, accounts,
      ...(saved?.clientId && !saved.connection ? { problem: slackReconnect } : {}),
      ...(accounts.length && !first ? { problem: "Signed out. Reconnect to keep using it." } : {}),
      ...pendingView,
      ...(!pending && this.failed.has(id) ? { signInFailed: this.failed.get(id) } : {}),
      ...(cache?.toolCount !== undefined ? { toolCount: cache.toolCount } : {}),
      ...(cache?.toolChanges ? { toolChanges: cache.toolChanges } : {}),
      ...(record?.showAppsInChat ? { showAppsInChat: true } : {}),
      ...(record?.readOnlyByUser ? { readOnlyByUser: true } : {}),
      ...(record?.capabilityChange?.length ? { capabilityChange: record.capabilityChange } : {}),
    };
    if (custom && record) {
      status.enabled = record.enabled !== false;
      status.server = {
        transport: record.transport ?? "http", url: record.url, command: record.command, args: record.args,
        headerNames: Object.keys(record.headers ?? {}), envNames: Object.keys(record.env ?? {}),
        signsIn: Boolean(record.oauth), timeoutMs: record.timeoutMs ?? CALL_TIMEOUT.default, resultLimit: record.resultLimit ?? RESULT_LIMIT.default,
        ...(record.oauthClient ? { oauthClient: { clientId: record.oauthClient.clientId, scopes: record.oauthClient.scopes, redirectUrl: record.oauthClient.redirectUrl, secretSaved: Boolean(record.oauthClient.clientSecret) } } : {}),
      };
      if (record.offReason) status.offReason = record.offReason;
      if (record.keysRefused) status.keysRefused = record.keysRefused;
      if (record.preset) status.preset = record.preset;
      const missing = Object.entries({ ...record.headers, ...record.env }).filter(([, value]) => value === "").map(([name]) => name);
      if (missing.length) status.missingKeys = missing;
      if (status.enabled && cache?.health) status.problem = record.transport === "stdio" ? `Doesn't start: ${cache.health} It's checked again on its own.` : `Not connected: ${cache.health}`;
    }
    return status;
  }
  async connectedAccounts(): Promise<ConnectorSelection[]> {
    return (await this.statuses()).flatMap(({ id, accounts }) => (accounts ?? []).filter(entry => !entry.signedOut).map(entry => ({ id, connectionId: entry.connectionId })));
  }
  private noteTools(account: string, id: ConnectorId, update: CacheEntry): Promise<void> {
    return this.files.updateCache(account, cache => {
      const previous = cache[id]?.toolDigests;
      // A changed tool list is kept until the next change, so Settings can say what changed; grants include each tool's digest and lapse on their own.
      const changes = update.toolDigests && previous ? toolChanges(previous, update.toolDigests, Date.now()) : null;
      cache[id] = { ...cache[id], ...update, ...(changes ? { toolChanges: changes } : {}), checkedAt: Date.now() };
      if (update.health === undefined) delete cache[id]!.health;
    });
  }

  // Custom servers -----------------------------------------------------------------------------

  /** Throws when the server is already in the directory or among the person's custom servers. */
  private async checkDuplicate(account: string, spec: CustomServerSpec, except?: ConnectorId) {
    if (spec.transport !== "stdio") {
      const listed = connectorDirectory.find(item => checkedConnectorUrl(item.url) === spec.url);
      if (listed) throw new Error(`${listed.name} is already in the directory. Connect it there.`);
    }
    const key = (value: CustomServerSpec) => value.transport === "stdio" ? JSON.stringify([value.command, value.args ?? []]) : value.url;
    for (const file of await this.files.list(account)) {
      if (file.slot || file.id === except || !CUSTOM_CONNECTOR_ID.test(file.id)) continue;
      const record = (await this.files.read(account, file.id).catch(() => null))?.remote;
      if (record && key(specOf(record)) === key(spec)) throw new Error("You already added this server.");
    }
  }
  /**
   * Saves a custom server. `enabled: false` only saves it. With `test`, it connects (signing in when the
   * server asks), lists its tools and turns on once it answers; a failed test leaves it saved but off.
   */
  async addCustomServer(input: CustomServerSpec, options: { enabled: boolean; test?: boolean; preset?: string; addedBy?: "bot" }): Promise<ConnectorStatus> {
    // A key typed among the arguments moves into the server's masked environment.
    const spec = checkedServerSpec(liftSecretArgs(input).spec);
    const account = await this.signedIn();
    if (!await this.options.encryption.available()) throw new Error("Unlock secure credential storage before adding a server.");
    await this.checkDuplicate(account, spec);
    const id = "custom-" + randomBytes(8).toString("hex");
    const record: RemoteRecord = {
      kind: "remote", name: spec.name, label: serverWhere(spec), connectionId: randomUUID(), transport: spec.transport,
      ...(spec.transport === "stdio" ? { command: spec.command, args: spec.args ?? [], ...(spec.env ? { env: spec.env } : {}) } : { url: spec.url, ...(spec.headers ? { headers: spec.headers } : {}) }),
      ...(spec.timeoutMs !== undefined ? { timeoutMs: spec.timeoutMs } : {}), ...(spec.resultLimit !== undefined ? { resultLimit: spec.resultLimit } : {}),
      enabled: options.enabled && !options.test, offByUser: !options.enabled,
      ...(options.preset && /^[a-z0-9-]{1,40}$/.test(options.preset) ? { preset: options.preset } : {}),
      // A server a bot added must stay at a public address: every connect checks it again (DNS can change).
      ...(options.addedBy === "bot" ? { addedBy: "bot" as const } : {}),
    };
    await this.files.write(account, id, "", record);
    this.options.changed();
    if (options.test) await this.test(id);
    return this.statusOf(id);
  }
  private async statusOf(id: ConnectorId): Promise<ConnectorStatus> {
    const status = (await this.statuses()).find(entry => entry.id === id);
    if (!status) throw new Error("This connector was removed.");
    return status;
  }
  /** Changes a custom server's settings. A blank header or variable value keeps the saved one. Then tests it. */
  async updateCustomServer(id: unknown, input: CustomServerSpec, options: { clientSecret?: string | null; oauthClient?: OAuthClient | null } = {}): Promise<ConnectorStatus> {
    const checkedId = checkedConnector(id);
    const account = await this.signedIn();
    const record = await this.customRecord(account, checkedId);
    const keep = (values: Record<string, string> | undefined, saved: Record<string, string> | undefined) =>
      values && Object.fromEntries(Object.entries(values).map(([name, value]) => [name, value === "" && saved?.[name] !== undefined ? saved[name]! : value]));
    const spec = checkedServerSpec(liftSecretArgs({ ...input, headers: keep(input.headers, record.headers), env: keep(input.env, record.env) }).spec);
    if (spec.transport !== record.transport && (spec.transport === "stdio") !== (record.transport === "stdio")) throw new Error("A server can't switch between a command and a URL. Add it as a new server.");
    await this.checkDuplicate(account, spec, checkedId);
    let oauthClient = record.oauthClient;
    if (options.oauthClient === null) oauthClient = undefined;
    else if (options.oauthClient) {
      const clientId = options.oauthClient.clientId?.trim();
      if (!clientId || clientId.length > 256 || /\s/.test(clientId)) throw new Error("Enter the sign-in app's client ID.");
      const redirectUrl = options.oauthClient.redirectUrl?.trim();
      if (redirectUrl) { const url = new URL(redirectUrl); if (url.protocol !== "http:" || !["127.0.0.1", "localhost"].includes(url.hostname)) throw new Error("The redirect URI must be an http://127.0.0.1 or http://localhost address on this computer."); }
      const scopes = options.oauthClient.scopes?.trim().replace(/\s+/g, " ");
      oauthClient = { clientId, ...(scopes ? { scopes } : {}), ...(redirectUrl ? { redirectUrl } : {}), ...(record.oauthClient?.clientSecret ? { clientSecret: record.oauthClient.clientSecret } : {}) };
    }
    if (oauthClient && options.clientSecret === null) delete oauthClient.clientSecret;
    else if (oauthClient && typeof options.clientSecret === "string" && options.clientSecret) oauthClient.clientSecret = options.clientSecret;
    const moved = spec.url !== record.url || oauthClient?.clientId !== record.oauthClient?.clientId;
    // A change to what the server runs, reaches or receives is reviewed before it runs again: nothing starts until the person turns it on.
    const delta = capabilityDelta(record.reviewed ?? serverCapabilities(specOf(record)), serverCapabilities(spec));
    const next: RemoteRecord = {
      kind: "remote", name: spec.name, label: serverWhere(spec), connectionId: record.connectionId, transport: spec.transport,
      ...(spec.transport === "stdio" ? { command: spec.command, args: spec.args ?? [], ...(spec.env ? { env: spec.env } : {}) } : { url: spec.url, ...(spec.headers ? { headers: spec.headers } : {}) }),
      ...(spec.timeoutMs !== undefined ? { timeoutMs: spec.timeoutMs } : {}), ...(spec.resultLimit !== undefined ? { resultLimit: spec.resultLimit } : {}),
      ...(oauthClient ? { oauthClient } : {}), ...(record.oauth && !moved ? { oauth: record.oauth } : {}),
      ...(record.showAppsInChat ? { showAppsInChat: true } : {}), ...(record.preset ? { preset: record.preset } : {}),
      ...(record.readOnlyByUser && !delta.length ? { readOnlyByUser: true } : {}),
      ...(delta.length ? { capabilityChange: delta } : {}), ...(record.reviewed ? { reviewed: record.reviewed } : {}),
      enabled: false, offByUser: false,
    };
    await this.files.write(account, checkedId, "", next);
    // Accounts signed in at the old address can't follow it.
    if (moved) for (const file of await this.files.list(account)) if (file.id === checkedId && file.slot) await this.files.remove(account, checkedId, file.slot);
    this.invalidate(checkedId);
    if (delta.length) { this.options.changed(); return this.statusOf(checkedId); }
    return this.test(checkedId);
  }

  /** Connects once to check a connector; for a custom server, turns it on when it passes unless the person turned it off. */
  async test(id: unknown): Promise<ConnectorStatus> {
    const checkedId = checkedConnector(id);
    const account = await this.signedIn();
    if (!CUSTOM_CONNECTOR_ID.test(checkedId)) {
      const selection = (await this.connectedAccounts()).filter(entry => entry.id === checkedId);
      if (!selection.length) throw new Error("Connect it first.");
      const sessions = await this.sessions(selection, AbortSignal.timeout(60_000));
      await Promise.allSettled(sessions.map(session => session.close()));
      if (!sessions.length) throw new Error(`${connectorName(checkedId)} did not answer. Reconnect it.`);
      return this.statusOf(checkedId);
    }
    const record = await this.customRecord(account, checkedId);
    const entry = this.begin(checkedId);
    let result: TestResult;
    try { result = await this.runTest(account, checkedId, record, entry); }
    finally { this.end(checkedId, entry); }
    const latest = (await this.files.read(account, checkedId).catch(() => null))?.remote;
    // A result speaks only for the settings it tested: an edit while it ran keeps the edit's own state.
    if (!latest || latest.connectionId !== record.connectionId || JSON.stringify(specOf(latest)) !== JSON.stringify(specOf(record))) return this.statusOf(checkedId);
    const next: RemoteRecord = { ...latest };
    delete next.offReason; delete next.keysRefused; delete next.signedOut;
    if (result.ok) {
      // A person ran this test (Test, or turning the server on) after seeing the change.
      delete next.capabilityChange;
      next.reviewed = serverCapabilities(specOf(latest));
      next.enabled = !latest.offByUser;
      if (result.oauth) next.oauth = result.oauth;
      await this.noteTools(account, checkedId, { toolCount: result.toolCount });
    } else {
      next.enabled = false;
      next.offReason = result.reason;
      if (result.keysRefused) next.keysRefused = result.keysRefused;
    }
    await this.files.write(account, checkedId, "", next);
    this.invalidate(checkedId);
    this.options.changed();
    return this.statusOf(checkedId);
  }
  private async runTest(account: string, id: ConnectorId, record: RemoteRecord, entry: Pending): Promise<TestResult> {
    const signal = AbortSignal.any([entry.controller.signal, AbortSignal.timeout(15 * 60_000)]);
    try {
      if (record.transport === "stdio") return { ok: true, toolCount: (await probeStdio(specOf(record), signal)).length };
      const server = this.remoteServer(id, record);
      // A saved sign-in is tested through the store chats use, so a refresh here and one in a chat take
      // turns and both land on disk; only a first sign-in is held in memory and saved with the result.
      const shared = record.oauth ? this.remoteStore(account, id, "", record.connectionId, server.url) : null;
      const { session, oauth } = await this.openSigningIn(server, record, shared ?? RemoteOAuthStore.memory(), entry, signal);
      const toolCount = session.tools.length;
      await session.close().catch(() => {});
      if (await this.options.account() !== account) return { ok: false, reason: "Your Exp Desktop account changed." };
      return { ok: true, toolCount, ...(shared ? {} : { oauth }) };
    } catch (error) {
      if (error instanceof KeysRefusedError) return { ok: false, reason: error.message, keysRefused: { status: error.status, names: error.names } };
      if (entry.controller.signal.aborted) return { ok: false, reason: "Sign-in didn't finish. Try again." };
      return { ok: false, reason: (error as Error).message };
    }
  }
  /** Opens a remote session, running the browser sign-in once if the server asks for it. */
  private async openSigningIn(server: RemoteServer, record: RemoteRecord, store: RemoteOAuthStore, entry: Pending, signal: AbortSignal) {
    const ref = { namespace: server.id, label: record.label, connectionId: record.connectionId, configHash: "" };
    let challenge: OAuthChallenge | undefined;
    let session: ConnectorSession;
    try { session = await openRemoteSession(server, ref, store, signal, this.options.fetch, signal, value => { challenge = value; }); }
    catch (error) {
      if (!needsSignIn(error)) throw error;
      const pasted = (wait: AbortSignal) => new Promise<string | undefined>(resolve => {
        entry.paste = url => resolve(url);
        wait.addEventListener("abort", () => resolve(undefined), { once: true });
      });
      try { await signInRemote(server, store, challenge, this.opener(entry), signal, pasted); }
      catch (failure) {
        // A 401 that names no sign-in server and offers no registration is a missing key, not a sign-in.
        if (!signal.aborted && !server.oauthClient && !challenge?.resourceMetadataUrl && /registration|discover|metadata/i.test((failure as Error).message)) {
          throw new KeysRefusedError(server.name, 401, Object.keys(server.headers ?? {}));
        }
        throw failure;
      }
      session = await openRemoteSession(server, ref, store, signal, this.options.fetch);
    }
    return { session, oauth: await store.load() };
  }

  async setEnabled(id: unknown, enabled: unknown): Promise<ConnectorStatus> {
    const checkedId = checkedConnector(id);
    if (typeof enabled !== "boolean") throw new Error("Choose on or off.");
    const account = await this.signedIn();
    const record = await this.customRecord(account, checkedId);
    if (enabled) {
      await this.files.write(account, checkedId, "", { ...record, offByUser: false });
      return this.test(checkedId);
    }
    const next: RemoteRecord = { ...record, enabled: false, offByUser: true };
    delete next.offReason;
    await this.files.write(account, checkedId, "", next);
    this.invalidate(checkedId);
    this.options.changed();
    return this.statusOf(checkedId);
  }
  /** Per-connector options: MCP App views in the chat, the call time limit and the result size limit. */
  async setOptions(id: unknown, options: { showAppsInChat?: unknown; readOnly?: unknown; timeoutMs?: unknown; resultLimit?: unknown }): Promise<void> {
    const checkedId = checkedConnector(id);
    if (isBuiltin(checkedId)) throw new Error("This connector has fixed settings.");
    const account = await this.signedIn();
    const record = (await this.files.read(account, checkedId))?.remote;
    if (!record) throw new Error("Connect it first.");
    const next: RemoteRecord = { ...record };
    if (options.showAppsInChat !== undefined) {
      if (typeof options.showAppsInChat !== "boolean") throw new Error("Choose on or off.");
      if (options.showAppsInChat) next.showAppsInChat = true; else delete next.showAppsInChat;
    }
    if (options.readOnly !== undefined) {
      if (typeof options.readOnly !== "boolean") throw new Error("Choose on or off.");
      if (options.readOnly) next.readOnlyByUser = true; else delete next.readOnlyByUser;
    }
    // The spec checker owns the bounds and their messages.
    const bounds = checkedServerSpec({ name: record.name, transport: "stdio", command: "x", timeoutMs: options.timeoutMs, resultLimit: options.resultLimit });
    if (options.timeoutMs !== undefined) next.timeoutMs = bounds.timeoutMs;
    if (options.resultLimit !== undefined) next.resultLimit = bounds.resultLimit;
    await this.files.write(account, checkedId, "", next);
    this.invalidate(checkedId);
    this.options.changed();
  }

  // Sign-in and accounts ----------------------------------------------------------------------

  async connect(id: ConnectorId, override?: string) {
    checkedConnector(id);
    // A custom server's sign-in is its test: it keeps its settings and turns on when it answers.
    if (CUSTOM_CONNECTOR_ID.test(id)) { await this.test(id); return; }
    const entry = this.begin(id);
    const signal = AbortSignal.any([entry.controller.signal, AbortSignal.timeout(15 * 60_000)]);
    try {
      const account = await this.options.account();
      signal.throwIfAborted();
      if (!account) throw new Error("Sign in to Exp Desktop first.");
      const previous = await this.files.read(account, id);
      if (!isBuiltin(id)) {
        const listed = directoryConnector(id)!;
        await this.connectRemote(account, id, "", { kind: "remote", name: listed.name, url: listed.url, label: new URL(listed.url).host, connectionId: randomUUID(),
          ...(previous?.remote?.showAppsInChat ? { showAppsInChat: true } : {}), ...(previous?.remote?.readOnlyByUser ? { readOnlyByUser: true } : {}), ...(previous?.remote?.timeoutMs ? { timeoutMs: previous.remote.timeoutMs } : {}),
          ...(previous?.remote?.resultLimit !== undefined ? { resultLimit: previous.remote.resultLimit } : {}) }, entry, signal);
        return;
      }
      const clientId = override ?? previous?.clientId ?? this.options.clientIds[id];
      await this.connectBuiltin(account, id, "", clientId, undefined, entry, signal);
    } catch (error) {
      if (entry.controller.signal.aborted) return;
      this.failed.set(id, /access_denied|denied|declined/i.test((error as Error)?.message ?? "") ? "declined" : "failed");
      throw error;
    } finally { this.end(id, entry); }
  }
  private async connectBuiltin(account: string, id: BuiltinConnectorId, slot: string, clientId: unknown, label: string | undefined, entry: Pending, signal: AbortSignal) {
    if (typeof clientId !== "string" || !/^[a-zA-Z0-9._-]{3,110}$/.test(clientId)) throw new Error("Enter the public app client ID.");
    if (!await this.options.encryption.available()) throw new Error("Unlock secure credential storage before connecting.");
    const grant = await authorizeConnector(id, clientId, this.opener(entry), code => { entry.code = code; this.options.changed(); }, signal, this.options.fetch);
    const connection: Connection = { ...grant, connectionId: randomUUID(), ...(slot ? { slot, label: label ?? grant.label } : {}) };
    const session = await openConnectorSession(id, connection, async () => connection.accessToken, signal, this.options.fetch);
    try {
      if (await this.options.account() !== account) throw new Error("Your Exp Desktop account changed. Connect again.");
      const replaced = await this.connectionIdOf(account, id, slot);
      await this.files.write(account, id, slot, connection, signal);
      if (replaced) this.invalidate(id, replaced);
      await this.noteTools(account, id, { toolCount: session.tools.length, toolDigests: toolDigests(session.tools) });
    } finally { await session.close().catch(() => {}); }
  }
  private remoteServer(id: ConnectorId, record: RemoteRecord): RemoteServer {
    const listed = directoryConnector(id);
    if (listed) return { id, name: listed.name, url: listed.url };
    if (!record.url) throw new Error("This server has no URL.");
    return { id, name: record.name, url: record.url, transport: record.transport === "sse" ? "sse" : "http", headers: record.headers, oauthClient: record.oauthClient,
      ...(record.addedBy === "bot" ? { publicOnly: true, ...(this.options.lookup ? { lookup: this.options.lookup } : {}) } : {}) };
  }
  private async connectRemote(account: string, id: ConnectorId, slot: string, record: RemoteRecord, entry: Pending, signal: AbortSignal, config?: RemoteRecord) {
    if (!await this.options.encryption.available()) throw new Error("Unlock secure credential storage before connecting.");
    const { session, oauth } = await this.openSigningIn(this.remoteServer(id, config ?? record), record, RemoteOAuthStore.memory(), entry, signal);
    try {
      if (await this.options.account() !== account) throw new Error("Your Exp Desktop account changed. Connect again.");
      const replaced = await this.connectionIdOf(account, id, slot);
      await this.files.write(account, id, slot, { ...record, ...(oauth ? { oauth } : {}) }, signal);
      if (replaced) this.invalidate(id, replaced);
      await this.noteTools(account, id, { toolCount: session.tools.length, toolDigests: toolDigests(session.tools) });
    } finally { await session.close().catch(() => {}); }
  }
  /** Signs in another account of a connector, kept beside the first under its own label. */
  async addAccount(id: unknown, labelInput: unknown): Promise<void> {
    const checkedId = checkedConnector(id);
    const label = checkedLabel(labelInput);
    const account = await this.signedIn();
    const existing = await this.files.accounts(account, checkedId);
    const first = existing.find(file => !file.slot)?.saved;
    if (!existing.length || (!first?.connection && !first?.remote)) throw new Error("Connect the first account before adding another.");
    const config = first.remote;
    if (config?.transport === "stdio") throw new Error("A command server has one account. Add it again with other settings instead.");
    if (CUSTOM_CONNECTOR_ID.test(checkedId) && !config?.oauth) throw new Error("This server has no sign-in, so it has one account.");
    const labels = existing.flatMap(file => [file.saved.connection?.label, file.saved.remote?.label]).filter(Boolean).map(text => text!.toLowerCase());
    if (labels.includes(label.toLowerCase())) throw new Error(`An account of ${connectorName(checkedId, config)} is already called ${label}. Choose another label.`);
    const slots = new Set(existing.map(file => file.slot));
    let slot = slotFor(label), n = 2;
    while (slots.has(slot)) slot = `${slotFor(label).slice(0, 20)}-${n++}`;
    const entry = this.begin(checkedId);
    const signal = AbortSignal.any([entry.controller.signal, AbortSignal.timeout(15 * 60_000)]);
    try {
      if (isBuiltin(checkedId)) await this.connectBuiltin(account, checkedId, slot, first.connection?.clientId ?? first.clientId ?? this.options.clientIds[checkedId], label, entry, signal);
      else {
        const url = directoryConnector(checkedId)?.url ?? config!.url!;
        await this.connectRemote(account, checkedId, slot, { kind: "remote", name: connectorName(checkedId, config), url, label, connectionId: randomUUID(), slot }, entry, signal, config);
      }
    } catch (error) {
      if (entry.controller.signal.aborted) return;
      throw error;
    } finally { this.end(checkedId, entry); }
  }
  /**
   * Signs the chosen account in again: the first account as Connect does, an added one in its own
   * slot under its label, so the other accounts stay as they are.
   */
  async reconnectAccount(id: unknown, connectionId: unknown): Promise<void> {
    const checkedId = checkedConnector(id);
    const account = await this.signedIn();
    const existing = await this.files.accounts(account, checkedId);
    const file = existing.find(entry => (entry.saved.connection ?? entry.saved.remote)?.connectionId === connectionId);
    if (!file) throw new Error("This account was already signed out.");
    if (!file.slot) return this.connect(checkedId);
    const first = existing.find(entry => !entry.slot)?.saved;
    const entry = this.begin(checkedId);
    const signal = AbortSignal.any([entry.controller.signal, AbortSignal.timeout(15 * 60_000)]);
    try {
      if (isBuiltin(checkedId)) {
        const label = file.saved.connection?.label;
        await this.connectBuiltin(account, checkedId, file.slot, file.saved.connection?.clientId ?? first?.connection?.clientId ?? first?.clientId ?? this.options.clientIds[checkedId], label, entry, signal);
      } else {
        const saved = file.saved.remote!;
        const config = CUSTOM_CONNECTOR_ID.test(checkedId) ? first?.remote : undefined;
        if (CUSTOM_CONNECTOR_ID.test(checkedId) && !config) throw new Error("This server was removed. Add it again.");
        const url = directoryConnector(checkedId)?.url ?? config!.url!;
        await this.connectRemote(account, checkedId, file.slot, { kind: "remote", name: connectorName(checkedId, config), url, label: saved.label, connectionId: randomUUID(), slot: file.slot }, entry, signal, config);
      }
    } catch (error) {
      if (entry.controller.signal.aborted) return;
      throw error;
    } finally { this.end(checkedId, entry); }
  }
  /** Signs one account out: revokes its tokens where the server offers that, then forgets them. */
  async disconnectAccount(id: unknown, connectionId: unknown): Promise<void> {
    const checkedId = checkedConnector(id);
    const account = await this.signedIn();
    const file = (await this.files.accounts(account, checkedId)).find(entry => (entry.saved.connection ?? entry.saved.remote)?.connectionId === connectionId);
    if (!file) throw new Error("This account was already signed out.");
    const remote = file.saved.remote;
    if (remote?.oauth) await revokeRemote(remote.oauth, this.options.fetch).catch(() => false);
    this.invalidate(checkedId, (file.saved.connection ?? file.saved.remote)!.connectionId);
    if (!file.slot && CUSTOM_CONNECTOR_ID.test(checkedId) && remote) {
      // A custom server keeps its settings; its sign-in goes, and so does its identity: whoever signs in
      // next is a new connection, so no chat, chat grant or Always allow given to this account carries over.
      const next: RemoteRecord = { ...remote, signedOut: true, connectionId: randomUUID() };
      delete next.oauth; delete next.readOnlyByUser;
      await this.files.write(account, checkedId, "", next);
    } else await this.files.remove(account, checkedId, file.slot);
    this.options.changed();
  }
  async reopenSignIn(id: unknown): Promise<void> {
    const url = this.pending.get(checkedConnector(id))?.url;
    if (!url) throw new Error("No sign-in is waiting.");
    await this.options.open(url);
  }
  completeSignIn(id: unknown, redirectUrl: unknown): void {
    const entry = this.pending.get(checkedConnector(id));
    if (!entry?.paste) throw new Error("No sign-in is waiting.");
    if (typeof redirectUrl !== "string" || !redirectUrl.trim() || redirectUrl.length > 8_192) throw new Error("Paste the full address from the browser.");
    entry.paste(redirectUrl.trim());
  }
  cancel(id: ConnectorId) { this.pending.get(checkedConnector(id))?.controller.abort(); }
  /** Ends the sessions of one account of a connector, or of every account when no connection is named. */
  private invalidate(id: ConnectorId, connectionId?: string) {
    const accounts = this.lifetimes.get(id);
    if (!accounts) return;
    for (const [key, lifetime] of [...accounts]) {
      if (connectionId !== undefined && key !== connectionId) continue;
      lifetime.session.abort();
      accounts.delete(key);
    }
    if (!accounts.size) this.lifetimes.delete(id);
  }
  private lifetimeOf(id: ConnectorId, connectionId: string): ConnectorLifetime {
    const accounts = this.lifetimes.get(id) ?? new Map<string, ConnectorLifetime>();
    this.lifetimes.set(id, accounts);
    const lifetime = accounts.get(connectionId) ?? { session: new AbortController(), authorization: new AbortController() };
    accounts.set(connectionId, lifetime);
    return lifetime;
  }
  /** The connection saved in one account slot, if any: replacing it ends that account's sessions. */
  private async connectionIdOf(account: string, id: ConnectorId, slot: string): Promise<string | undefined> {
    const saved = await this.files.read(account, id, slot).catch(() => null);
    return (saved?.connection ?? saved?.remote)?.connectionId;
  }
  async reset() {
    for (const entry of this.pending.values()) entry.controller.abort();
    for (const id of [...this.lifetimes.keys()]) this.invalidate(id);
    await Promise.allSettled(this.disconnecting.values());
  }
  /** Removes a connector and every account of it (a custom server with its settings). */
  disconnect(id: ConnectorId): Promise<void> {
    checkedConnector(id);
    const existing = this.disconnecting.get(id);
    if (existing) return existing;
    this.cancel(id);
    this.invalidate(id);
    const removal = this.options.account()
      .then(async account => {
        if (!account) return;
        const files = await this.files.accounts(account, id).catch(() => []);
        await Promise.all(files.map(file => file.saved.remote?.oauth ? revokeRemote(file.saved.remote.oauth, this.options.fetch).catch(() => false) : undefined));
        await Promise.all([...new Set(["", ...files.map(file => file.slot)])].map(slot => this.files.remove(account, id, slot)));
      })
      .finally(() => {
        this.disconnecting.delete(id);
        this.options.changed();
      });
    this.disconnecting.set(id, removal);
    return removal;
  }

  // Sessions ----------------------------------------------------------------------------------

  /**
   * Remote OAuth state saved with the connection, shared by its chats and its tests. A refresh never
   * brings back a disconnected or replaced connection, or saves tokens for an address it moved from.
   */
  private remoteStore(account: string, id: ConnectorId, slot: string, connectionId: string, url: string): RemoteOAuthStore {
    const key = `${connectionId}\n${url}`;
    const shared = this.remoteLocks.get(key);
    if (shared) return shared;
    const store = new RemoteOAuthStore(async () => (await this.files.read(account, id, slot))?.remote?.oauth, async state => {
      const saved = (await this.files.read(account, id, slot))?.remote;
      if (saved?.connectionId !== connectionId || this.remoteServer(id, saved).url !== url) throw new Error("This connection changed. Refresh connectors in the conversation menu.");
      await this.files.write(account, id, slot, { ...saved, oauth: state });
    });
    this.remoteLocks.set(key, store);
    return store;
  }
  private refresh(account: string, id: BuiltinConnectorId, slot: string, connectionId: string, lifetime: ConnectorLifetime): Promise<Connection> {
    const pending = this.refreshing.get(connectionId);
    if (pending) return pending;
    const signal = lifetime.session.signal;
    // Another session may already have rotated the refresh token saved on disk.
    const renewal = this.files.read(account, id, slot).then(async stored => {
      signal.throwIfAborted();
      const saved = stored?.connection;
      if (stored && !saved) throw new SlackIdentityError(slackReconnect);
      if (!saved || saved.connectionId !== connectionId) throw new Error("This connection changed. Refresh connectors in the conversation menu.");
      if (!expiresSoon(saved)) return saved;
      try {
        const renewed: Connection = { ...await refreshGrant(id, saved, signal, this.options.fetch), connectionId, ...(slot ? { slot, label: saved.label } : {}) };
        await this.files.write(account, id, slot, renewed, signal);
        return renewed;
      } catch (error) {
        if (error instanceof SlackIdentityError) {
          // Refuse new calls and pending approvals. Already dispatched sends still need their delivery result.
          lifetime.authorization.abort(error);
          // Slack consumed the previous refresh token. Retain only the public client ID for reconnect.
          try { await this.files.write(account, id, slot, { clientId: saved.clientId }, signal); }
          finally { this.options.changed(); }
        }
        throw error;
      }
    }).finally(() => this.refreshing.delete(connectionId));
    this.refreshing.set(connectionId, renewal);
    return renewal;
  }
  /**
   * Opens a chat's connectors. `unavailable` hears each one the run goes without: its sign-in ended
   * (`signedOut`, also on every later run until it is reconnected) or it did not answer.
   */
  async sessions(selected: unknown, signal: AbortSignal, unavailable?: (name: string, id: ConnectorId, signedOut: boolean) => void): Promise<ConnectorSession[]> {
    if (!Array.isArray(selected) || selected.length > MAX_CHAT_CONNECTORS) throw new Error("Invalid chat connector selection.");
    const choices: ConnectorSelection[] = selected.map(choice => {
      if (!choice || typeof choice.connectionId !== "string") throw new Error("Refresh connectors in the conversation menu.");
      return { id: checkedConnector(choice.id), connectionId: choice.connectionId };
    });
    if (new Set(choices.map(c => c.id + "/" + c.connectionId)).size !== choices.length) throw new Error("Duplicate chat connector selection.");
    // Capture the lifetime before looking up the account so disconnect and account switches can cancel a starting run.
    const lifetimes = choices.filter(({ id }) => !this.disconnecting.has(id)).map(({ id, connectionId }) => ({ id, connectionId, lifetime: this.lifetimeOf(id, connectionId) }));
    if (!lifetimes.length) return [];
    const account = await this.options.account();
    if (!account) throw new Error("Sign in to Exp Desktop first.");
    const sessions = await Promise.all(lifetimes.map(async ({ id, connectionId, lifetime }) => {
      const active = AbortSignal.any([signal, lifetime.session.signal]);
      const authorized = AbortSignal.any([active, lifetime.authorization.signal]);
      let name = connectorName(id);
      try {
        authorized.throwIfAborted();
        const file = (await this.files.accounts(account, id)).find(entry => (entry.saved.connection ?? entry.saved.remote)?.connectionId === connectionId);
        // Disconnected or replaced accounts immediately lose access to this chat.
        if (!file) return null;
        const { slot, saved } = file;
        if (saved.remote?.signedOut) { unavailable?.(saved.remote.name || name, id, true); return null; }
        const session = saved.remote ? await this.openRemote(account, id, slot, saved.remote, active, lifetime, n => { name = n; })
          : await this.openBuiltin(account, id, slot, saved, active, lifetime, authorized);
        if (session) await this.noteTools(account, id, { toolCount: session.tools.length, toolDigests: toolDigests(session.tools) }).catch(() => {});
        return session;
      } catch (error) {
        if (!active.aborted) unavailable?.(name, id, needsSignIn(error));
        if (needsSignIn(error)) void this.markSignedOut(account, id, connectionId);
        // A bot-added server whose name now points into a private network: its row says why.
        if (error instanceof PublicAddressError) void this.noteTools(account, id, { health: error.message }).then(() => this.options.changed(), () => {});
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
  private async openRemote(account: string, id: ConnectorId, slot: string, stored: RemoteRecord, active: AbortSignal, lifetime: ConnectorLifetime, named: (name: string) => void): Promise<ConnectorSession | null> {
    const custom = CUSTOM_CONNECTOR_ID.test(id);
    const config = custom && slot ? (await this.files.read(account, id))?.remote : stored;
    if (!config || (custom && config.enabled === false) || stored.signedOut) return null;
    named(config.name);
    const ref = { namespace: slot ? `${id}-${slot}` : id, label: stored.label, connectionId: stored.connectionId, configHash: configHash(id, slot, custom ? config : undefined),
      timeoutMs: config.timeoutMs ?? this.options.callTimeoutMs?.(), resultLimit: config.resultLimit, ...(config.readOnlyByUser ? { trustedReadOnly: true } : {}) };
    if (config.transport === "stdio") return openStdioSession({ ...ref, id, name: config.name, secrets: Object.values(config.env ?? {}) }, specOf(config), active, lifetime.authorization.signal);
    const server = this.remoteServer(id, config);
    return openRemoteSession(server, ref, this.remoteStore(account, id, slot, stored.connectionId, server.url), active, this.options.fetch, lifetime.authorization.signal);
  }
  private async openBuiltin(account: string, id: ConnectorId, slot: string, saved: SavedConnector, active: AbortSignal, lifetime: ConnectorLifetime, authorized: AbortSignal): Promise<ConnectorSession | null> {
    const grant = saved.connection;
    if (!grant || !isBuiltin(id)) return null;
    let current = grant;
    const token = async () => {
      authorized.throwIfAborted();
      if (expiresSoon(current)) current = await this.refresh(account, id, slot, grant.connectionId, lifetime);
      authorized.throwIfAborted();
      return current.accessToken;
    };
    return openConnectorSession(id, { ...grant, slot: slot || undefined, configHash: configHash(id, slot) }, token, active, this.options.fetch, lifetime.authorization.signal, this.options.callTimeoutMs?.());
  }
  /** A server that asks to sign in again shows as signed out until the person reconnects. */
  private async markSignedOut(account: string, id: ConnectorId, connectionId: string) {
    const file = (await this.files.accounts(account, id).catch(() => [])).find(entry => entry.saved.remote?.connectionId === connectionId);
    if (!file?.saved.remote) return;
    await this.files.write(account, id, file.slot, { ...file.saved.remote, signedOut: true }).catch(() => {});
    this.options.changed();
  }

  // Health ------------------------------------------------------------------------------------

  /**
   * Starts each enabled command server to see that it still runs: failed ones again every 30
   * minutes, all of them every 6 hours, two at a time. Background checks never call a tool.
   */
  async checkHealth(all: boolean): Promise<void> {
    const account = await this.options.account();
    if (!account) return;
    const cache = await this.files.readCache(account);
    const due: { id: string; record: RemoteRecord }[] = [];
    for (const file of await this.files.list(account)) {
      if (file.slot || !CUSTOM_CONNECTOR_ID.test(file.id) || this.pending.has(file.id)) continue;
      const record = (await this.files.read(account, file.id).catch(() => null))?.remote;
      if (record?.transport === "stdio" && record.enabled !== false && (all || cache[file.id]?.health)) due.push({ id: file.id, record });
    }
    const run = async () => {
      for (let next = due.shift(); next; next = due.shift()) {
        try { await this.noteTools(account, next.id, { toolCount: (await probeStdio(specOf(next.record), AbortSignal.timeout(60_000))).length }); }
        catch (error) { await this.noteTools(account, next.id, { health: (error as Error).message }); }
      }
    };
    const before = due.length;
    await Promise.all([run(), run()]);
    if (before) this.options.changed();
  }
  /** Schedules health checks; returns the function that stops them. */
  startHealthChecks(): () => void {
    const first = setTimeout(() => void this.checkHealth(true).catch(() => {}), 15_000);
    const failed = setInterval(() => void this.checkHealth(false).catch(() => {}), HEALTH_FAILED_MS);
    const every = setInterval(() => void this.checkHealth(true).catch(() => {}), HEALTH_ALL_MS);
    for (const timer of [first, failed, every]) timer.unref?.();
    return () => { clearTimeout(first); clearInterval(failed); clearInterval(every); };
  }
}

/** For callers that add a URL server by name alone: the plain add, which throws when it did not turn on. */
export async function addUrlServer(connectors: DesktopConnectors, name: unknown, url: unknown): Promise<void> {
  const status = await connectors.addCustomServer({ name: checkedConnectorName(name), transport: "http", url: checkedConnectorUrl(url) }, { enabled: true, test: true });
  if (!status.enabled) {
    await connectors.disconnect(status.id);
    throw new Error(status.offReason ?? "The server did not answer.");
  }
}
export { checkedLabel };
