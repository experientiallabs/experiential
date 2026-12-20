import { McpClient, McpHttpError, StreamableHttpTransport, type McpTransport } from "@earendil-works/pi-mcp";
import {
  completeMcpSignIn, createMcpAuthProvider, listenForLoopbackSignIn, McpOAuthAuthorizationRequiredError, startMcpSignIn, waitForLoopbackSignIn,
  type McpOAuthServerStore, type McpOAuthSettings, type McpOAuthState, type OAuthCallbackPage, type OAuthChallenge,
} from "@earendil-works/pi-mcp/oauth";
import type { ConnectorSession } from "./connector-tools.js";
import type { OpenSignIn } from "./connector-auth.js";
import { mcpSession, redact, type McpServerRef } from "./connector-session.js";
import { SseTransport } from "./connector-sse.js";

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

function transportFor(server: RemoteServer, auth: ReturnType<typeof createMcpAuthProvider> | undefined, fetcher: typeof fetch, signal: AbortSignal): McpTransport {
  const guarded: typeof fetch = (url, init) => {
    // The transport uses DELETE with its own short timeout to close a cancelled session.
    const signals = [AbortSignal.timeout(30_000)];
    if (init?.method !== "DELETE") signals.push(signal);
    if (init?.signal) signals.push(init.signal);
    return fetcher(url, { ...init, redirect: "error", signal: AbortSignal.any(signals) });
  };
  if (server.transport === "sse") {
    // The event stream stays open for the whole session, so it gets the session's signal, not a timeout.
    const streaming: typeof fetch = (url, init) => init?.method === "GET"
      ? fetcher(url, { ...init, redirect: "error", signal: AbortSignal.any([signal, ...(init.signal ? [init.signal] : [])]) })
      : guarded(url, init);
    return new SseTransport({ url: server.url, headers: server.headers, authProvider: auth, fetch: streaming, maxMessageBytes: 32 * 1024 * 1024 });
  }
  return new StreamableHttpTransport({ url: server.url, headers: server.headers, authProvider: auth, fetch: guarded, openGetStream: false, maxMessageBytes: 32 * 1024 * 1024 });
}

/** Opens a remote MCP server and exposes each of its tools as a host tool that asks before every first use. */
export async function openRemoteSession(server: RemoteServer, ref: Omit<McpServerRef, "id" | "name" | "secrets">, store: RemoteOAuthStore, signal: AbortSignal,
  fetcher: typeof fetch = fetch, authorization: AbortSignal = signal, onChallenge: (challenge: OAuthChallenge) => void = () => {}): Promise<ConnectorSession> {
  // A server given its own headers authenticates with them; a 401 then means a key is wrong, not a sign-in.
  const keyed = Object.keys(server.headers ?? {}).length > 0 && !server.oauthClient;
  const auth = keyed ? undefined : createMcpAuthProvider({ serverUrl: server.url, store, settings: () => settingsOf(server), clientName: CLIENT_NAME, onChallenge });
  const client = new McpClient({ name: "exp-code", version: "1", requestTimeoutMs: 30_000 });
  const close = async () => { await client.close().catch(() => {}); await auth?.settled(); };
  const secrets = [server.url, ...Object.values(server.headers ?? {})];
  const full: McpServerRef = { ...ref, id: server.id, name: server.name, secrets, remote: true };
  try {
    await client.connect(transportFor(server, auth, fetcher, signal));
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
