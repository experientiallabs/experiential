import { McpClient, McpHttpError, StreamableHttpTransport, type McpTransport } from "@earendil-works/pi-mcp";
import {
  completeMcpSignIn, createMcpAuthProvider, discoverProtectedResourceMetadata, listenForLoopbackSignIn, McpOAuthAuthorizationRequiredError, startMcpSignIn, waitForLoopbackSignIn,
  type AuthorizationServerMetadata, type McpOAuthServerStore, type McpOAuthSettings, type McpOAuthState, type OAuthCallbackPage, type OAuthChallenge,
  type OAuthDiscoveryState,
} from "@earendil-works/pi-mcp/oauth";
import { checkPublicServerUrl, type Lookup } from "./crew/public-address.js";
import type { ConnectorSession } from "./connector-tools.js";
import type { OpenSignIn } from "./connector-auth.js";
import { mcpSession, redact, type McpServerRef } from "./connector-session.js";
import { SseTransport } from "./connector-sse.js";
import { CALL_TIMEOUT } from "../connector-spec.js";

/** The `client_name` remote servers show on their consent screen when exp-code registers itself. */
const CLIENT_NAME = "exp-code";

/** A server reached over the network: its address, how to speak to it, and what it is sent. */
export interface RemoteServer {
  id: string;
  name: string;
  url: string;
  transport?: "http" | "sse";
  headers?: Record<string, string>;
  /** A sign-in app registered with the server's provider, instead of registering exp-code on the fly. */
  oauthClient?: OAuthClient;
  /** A bot added it: refuse to connect unless its address resolves to public addresses only (checked on every connect). */
  publicOnly?: boolean;
  lookup?: Lookup;
}
export interface OAuthClient { clientId: string; clientSecret?: string; scopes?: string; redirectUrl?: string }
export interface RemoteConnection { label: string; connectionId: string }

/**
 * OAuth state for one remote server. The desktop host is the only process that refreshes these tokens,
 * so an in-process queue is the refresh lock: concurrent refreshes would spend a rotating refresh token twice.
 */
export class RemoteOAuthStore implements McpOAuthServerStore {
  private queue: Promise<unknown> = Promise.resolve();
  constructor(private readState: () => Promise<McpOAuthState | undefined>, private writeState: (state: McpOAuthState) => Promise<void>) {}
  load(): Promise<McpOAuthState | undefined> { return this.readState(); }
  save(state: McpOAuthState): Promise<void> { return this.writeState(state); }
  withRefreshLock<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.queue.then(fn);
    this.queue = run.catch(() => undefined);
    return run;
  }
  /** A store that keeps the state in memory, used while signing in before anything is saved. */
  static memory(initial?: McpOAuthState): RemoteOAuthStore {
    let state = initial;
    return new RemoteOAuthStore(async () => state, async next => { state = next; });
  }
}

/** True when the server needs the person to sign in (again) before it can be used. */
export function needsSignIn(error: unknown): boolean {
  return error instanceof McpOAuthAuthorizationRequiredError;
}
/** True when the server refused the headers it was sent: wrong or missing keys rather than a sign-in. */
export function keysRefused(error: unknown): number | null {
  return error instanceof McpHttpError && (error.status === 401 || error.status === 403) ? error.status : null;
}

function settingsOf(server: RemoteServer): McpOAuthSettings {
  const client = server.oauthClient;
  if (!client) return {};
  return { clientId: client.clientId, ...(client.clientSecret ? { clientSecret: client.clientSecret } : {}), ...(client.scopes ? { scope: client.scopes } : {}),
    ...(client.redirectUrl ? { callbackUrl: client.redirectUrl } : {}) };
}

function page(result: OAuthCallbackPage): string {
  const message = result.ok ? "You are connected. Return to Exp Desktop." : result.message;
  const escaped = message.replace(/[&<>"]/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[char]!);
  return `<!doctype html><meta charset="utf-8"><title>Exp Desktop</title><body style="font:15px system-ui;margin:15vh auto;max-width:28rem;text-align:center">${escaped}</body>`;
}

/** Microsoft's sign-in hosts (public cloud, US government, China). */
const MICROSOFT_LOGIN_HOSTS = new Set(["login.microsoftonline.com", "login.microsoftonline.us", "login.partner.microsoftonline.cn", "login.chinacloudapi.cn"]);
/** Entra's tenant-independent authorities: any work or school account, or a personal one, may sign in. */
const TENANT_INDEPENDENT = new Set(["common", "organizations", "consumers"]);

/**
 * Discovery for a server whose sign-in is Microsoft Entra's tenant-independent endpoint, or undefined
 * for every other server. Entra publishes `https://login.microsoftonline.com/{tenantid}/v2.0` as the
 * issuer of `/common/v2.0` (the account's own tenant fills it in later), which strict issuer checking
 * refuses (D-047). This accepts exactly that: the issuer template on the same Microsoft host and version,
 * with https endpoints on that host. Anything else is left to the library's strict check.
 */
export async function entraDiscovery(serverUrl: string, challenge: OAuthChallenge | undefined, fetcher: typeof fetch = fetch, signal?: AbortSignal): Promise<OAuthDiscoveryState | undefined> {
  let resource;
  try { resource = await discoverProtectedResourceMetadata(serverUrl, { resourceMetadataUrl: challenge?.resourceMetadataUrl, fetch: fetcher, signal }); }
  catch { return undefined; }
  const authority = resource.authorization_servers?.[0];
  if (!authority) return undefined;
  let url: URL;
  try { url = new URL(authority); } catch { return undefined; }
  if (url.protocol !== "https:" || url.port || !MICROSOFT_LOGIN_HOSTS.has(url.hostname)) return undefined;
  const [tenant, version, ...rest] = url.pathname.split("/").filter(Boolean);
  if (!tenant || !TENANT_INDEPENDENT.has(tenant.toLowerCase()) || (version !== undefined && version !== "v2.0") || rest.length) return undefined;
  const response = await fetcher(new URL(`/${tenant}${version ? `/${version}` : ""}/.well-known/openid-configuration`, url.origin), { signal, redirect: "error" }).catch(() => null);
  if (!response?.ok) return undefined;
  const metadata = await response.json().catch(() => null) as AuthorizationServerMetadata | null;
  if (!metadata || typeof metadata.issuer !== "string") return undefined;
  const sameHost = (value: unknown) => { try { const endpoint = new URL(String(value)); return endpoint.protocol === "https:" && endpoint.hostname === url.hostname && !endpoint.port; } catch { return false; } };
  const template = `https://${url.hostname}/{tenantid}${version ? `/${version}` : ""}`;
  // An issuer that matches its authority needs nothing from here: the library checks it as usual.
  if (metadata.issuer.replace(/\/$/, "") !== template) return undefined;
  if (!sameHost(metadata.authorization_endpoint) || !sameHost(metadata.token_endpoint)) return undefined;
  return { authorizationServerUrl: authority, authorizationServerMetadata: metadata, resourceMetadata: resource };
}

/**
 * Runs the browser sign-in for a server that answered with an OAuth challenge: discovery, the
 * pre-registered client or dynamic registration, and PKCE over a loopback redirect. `pasted` lets the
 * person paste the redirect URL instead, for a browser on another computer. Tokens stay in `store`.
 */
export async function signInRemote(server: RemoteServer, store: RemoteOAuthStore, challenge: OAuthChallenge | undefined, open: OpenSignIn, signal: AbortSignal,
  pasted?: (signal: AbortSignal) => Promise<string | undefined>): Promise<void> {
  const settings = settingsOf(server);
  const { callback, redirectUrl } = await listenForLoopbackSignIn({ serverUrl: server.url, store, settings, renderPage: page });
  const close = () => { void callback.close().catch(() => {}); };
  signal.addEventListener("abort", close, { once: true });
  try {
    // An Entra server: discovery is checked here and stored, so the library's sign-in and refreshes read it.
    const saved = await store.load();
    if (!saved?.discovery?.authorizationServerMetadata && !settings.authServerMetadataUrl) {
      const entra = await entraDiscovery(server.url, challenge, fetch, signal);
      const serverUrl = String(new URL(server.url));
      if (entra) await store.save({ ...(saved?.serverUrl === serverUrl ? saved : { serverUrl }), discovery: entra });
    }
    const options = { serverUrl: server.url, store, settings, redirectUrl, clientName: CLIENT_NAME, challenge, signal };
    const started = await startMcpSignIn(options);
    if (started.kind === "authorized") return;
    // Wait before opening the browser: the callback server drops a response nobody is waiting for.
    const response = waitForLoopbackSignIn({ callback, authorization: started, signal, promptForRedirectUrl: pasted });
    void response.catch(() => {});
    await open(started.authorizationUrl);
    await completeMcpSignIn({ ...options, authorization: started, response: await response });
  } finally {
    signal.removeEventListener("abort", close);
    await callback.close().catch(() => {});
  }
}

/**
 * Signs out: asks the authorization server to revoke the tokens when it advertises a revocation
 * endpoint (RFC 7009), then the caller forgets them. A failed revocation never keeps the tokens.
 */
export async function revokeRemote(state: McpOAuthState | undefined, fetcher: typeof fetch = fetch): Promise<boolean> {
  const endpoint = state?.discovery?.authorizationServerMetadata?.revocation_endpoint;
  const clientId = state?.clientInformation?.client_id;
  if (typeof endpoint !== "string" || !clientId || !state?.tokens) return false;
  let url: URL;
  try { url = new URL(endpoint); } catch { return false; }
  if (url.protocol !== "https:" && !["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)) return false;
  const secret = (state.clientInformation as { client_secret?: string }).client_secret;
  let revoked = false;
  for (const [token, hint] of [[state.tokens.refresh_token, "refresh_token"], [state.tokens.access_token, "access_token"]] as const) {
    if (!token) continue;
    const body = new URLSearchParams({ token, token_type_hint: hint, client_id: clientId, ...(secret ? { client_secret: secret } : {}) });
    const response = await fetcher(url, { method: "POST", body, redirect: "error", signal: AbortSignal.timeout(15_000) }).catch(() => null);
    revoked ||= Boolean(response?.ok);
  }
  return revoked;
}

/**
 * How long one HTTP request to a remote server may take. Setup, listing and cleanup requests get the
 * short `setupMs` bound; a tool call gets the server's configured call limit plus `callSlackMs`, so the
 * transport never stops a call (or the stream that carries its answer) before the client's own deadline.
 */
export const remoteBounds = { setupMs: 30_000, callSlackMs: 15_000 };

/** True when a POST body carries a `tools/call` request, the one request the call limit governs. */
function isToolCall(init: RequestInit | undefined): boolean {
  if (init?.method !== "POST" || typeof init.body !== "string") return false;
  try {
    const message = JSON.parse(init.body) as { method?: unknown };
    return message?.method === "tools/call";
  } catch { return false; }
}

function transportFor(server: RemoteServer, auth: ReturnType<typeof createMcpAuthProvider> | undefined, fetcher: typeof fetch, signal: AbortSignal, callTimeoutMs: number): McpTransport {
  const guarded: typeof fetch = (url, init) => {
    // The transport uses DELETE with its own short timeout to close a cancelled session.
    const bound = isToolCall(init) ? callTimeoutMs + remoteBounds.callSlackMs : remoteBounds.setupMs;
    const signals = [AbortSignal.timeout(bound)];
    if (init?.method !== "DELETE") signals.push(signal);
    if (init?.signal) signals.push(init.signal);
    return fetcher(url, { ...init, redirect: "error", signal: AbortSignal.any(signals) });
  };
  if (server.transport === "sse") {
    // The event stream stays open for the whole session, so it gets the session's signal, not a timeout.
    // A call's answer arrives on that stream, which the client's own call deadline bounds.
    const streaming: typeof fetch = (url, init) => init?.method === "GET"
      ? fetcher(url, { ...init, redirect: "error", signal: AbortSignal.any([signal, ...(init.signal ? [init.signal] : [])]) })
      : guarded(url, init);
    return new SseTransport({ url: server.url, headers: server.headers, authProvider: auth, fetch: streaming, maxMessageBytes: 32 * 1024 * 1024 });
  }
  return new StreamableHttpTransport({ url: server.url, headers: server.headers, authProvider: auth, fetch: guarded, openGetStream: false, maxMessageBytes: 32 * 1024 * 1024 });
}

/**
 * True for a header that carries a credential (Authorization, an API key, a token, a cookie and the
 * like) rather than routing information such as a tenant or workspace id.
 */
export function isCredentialHeader(name: string): boolean {
  return /auth|api-?key|token|secret|passw|credential|cookie|session|(^|-)key$|signature/.test(name.toLowerCase().replaceAll("_", "-"));
}

/** Opens a remote MCP server and exposes each of its tools as a host tool that asks before every first use. */
export async function openRemoteSession(server: RemoteServer, ref: Omit<McpServerRef, "id" | "name" | "secrets">, store: RemoteOAuthStore, signal: AbortSignal,
  fetcher: typeof fetch = fetch, authorization: AbortSignal = signal, onChallenge: (challenge: OAuthChallenge) => void = () => {}): Promise<ConnectorSession> {
  // A bot-added server's name could point elsewhere since it was added: check again before any request.
  if (server.publicOnly) await checkPublicServerUrl(new URL(server.url), server.lookup);
  // A server given its own credential header authenticates with it; a 401 then means a key is wrong, not a sign-in.
  // Other headers (a tenant or routing id) leave the server's own sign-in in place.
  const keyed = Object.keys(server.headers ?? {}).some(isCredentialHeader) && !server.oauthClient;
  const auth = keyed ? undefined : createMcpAuthProvider({ serverUrl: server.url, store, settings: () => settingsOf(server), clientName: CLIENT_NAME, onChallenge });
  const client = new McpClient({ name: "exp-code", version: "1", requestTimeoutMs: remoteBounds.setupMs });
  const close = async () => { await client.close().catch(() => {}); await auth?.settled(); };
  const secrets = [server.url, ...Object.values(server.headers ?? {})];
  const full: McpServerRef = { ...ref, id: server.id, name: server.name, secrets, remote: true };
  try {
    await client.connect(transportFor(server, auth, fetcher, signal, ref.timeoutMs ?? CALL_TIMEOUT.default));
    const listed = await client.listTools({ signal });
    return mcpSession(client, full, listed, { signal, authorization, close,
      signInHint: error => needsSignIn(error) ? `Sign in to ${server.name} again in Settings → Connectors to keep using it.` : null });
  } catch (error) {
    await close();
    if (needsSignIn(error)) throw error;
    const status = keysRefused(error);
    if (status) throw new KeysRefusedError(server.name, status, Object.keys(server.headers ?? {}));
    if (error instanceof McpHttpError) throw new Error(`${server.name} refused this connection (HTTP ${error.status}). Check the URL and your access, then reconnect.`);
    throw new Error(redact((error as Error)?.message ?? String(error), secrets));
  }
}

/** The server answered 401 or 403 to the headers it was sent. */
export class KeysRefusedError extends Error {
  constructor(name: string, readonly status: number, readonly names: string[]) {
    super(names.length ? `${name} didn't accept the keys (HTTP ${status}). Check the values of ${names.join(", ")}.` : `${name} answered HTTP ${status}: it probably needs a key. Add it with Fix the keys.`);
  }
}
