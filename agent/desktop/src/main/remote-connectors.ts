import { createMcpToolName, McpClient, McpHttpError, normalizeMcpInputSchema, StreamableHttpTransport, toLlmContent } from "@earendil-works/pi-mcp";
import {
  completeMcpSignIn, createMcpAuthProvider, listenForLoopbackSignIn, McpOAuthAuthorizationRequiredError, startMcpSignIn, waitForLoopbackSignIn,
  type McpOAuthServerStore, type McpOAuthState, type OAuthCallbackPage, type OAuthChallenge,
} from "@earendil-works/pi-mcp/oauth";
import type { HostTool } from "../../../src/runner/host-tools.js";
import type { ConnectorSession } from "./connector-tools.js";
import type { OpenSignIn } from "./connector-auth.js";

/** The `client_name` remote servers show on their consent screen when exp-code registers itself. */
const CLIENT_NAME = "exp-code";
const DESCRIPTION_LIMIT = 2_000;
const REQUEST_LIMIT = 256 * 1024;
const OUTPUT_LIMIT = 40_000;

export interface RemoteServer { id: string; name: string; url: string }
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
  static memory(): RemoteOAuthStore {
    let state: McpOAuthState | undefined;
    return new RemoteOAuthStore(async () => state, async next => { state = next; });
  }
}

/** True when the server needs the person to sign in (again) before it can be used. */
export function needsSignIn(error: unknown): boolean {
  return error instanceof McpOAuthAuthorizationRequiredError;
}

function page(result: OAuthCallbackPage): string {
  const message = result.ok ? "You are connected. Return to exp-code." : result.message;
  const escaped = message.replace(/[&<>"]/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[char]!);
  return `<!doctype html><meta charset="utf-8"><title>exp-code</title><body style="font:15px system-ui;margin:15vh auto;max-width:28rem;text-align:center">${escaped}</body>`;
}

/**
 * Runs the browser sign-in for a server that answered with an OAuth challenge: discovery, dynamic client
 * registration, and PKCE over a loopback redirect. The resulting tokens stay in `store`.
 */
export async function signInRemote(server: RemoteServer, store: RemoteOAuthStore, challenge: OAuthChallenge | undefined, open: OpenSignIn, signal: AbortSignal): Promise<void> {
  const { callback, redirectUrl } = await listenForLoopbackSignIn({ serverUrl: server.url, store, settings: {}, renderPage: page });
  const close = () => { void callback.close().catch(() => {}); };
  signal.addEventListener("abort", close, { once: true });
  try {
    const options = { serverUrl: server.url, store, settings: {}, redirectUrl, clientName: CLIENT_NAME, challenge, signal };
    const started = await startMcpSignIn(options);
    if (started.kind === "authorized") return;
    // Wait before opening the browser: the callback server drops a response nobody is waiting for.
    const response = waitForLoopbackSignIn({ callback, authorization: started, signal });
    void response.catch(() => {});
    await open(started.authorizationUrl);
    await completeMcpSignIn({ ...options, authorization: started, response: await response });
  } finally {
    signal.removeEventListener("abort", close);
    await callback.close().catch(() => {});
  }
}

/** Opens a remote MCP server and exposes each of its tools as a host tool that asks before every first use. */
export async function openRemoteSession(server: RemoteServer, connection: RemoteConnection, store: RemoteOAuthStore, signal: AbortSignal,
  fetcher: typeof fetch = fetch, authorization: AbortSignal = signal, onChallenge: (challenge: OAuthChallenge) => void = () => {}): Promise<ConnectorSession> {
  const auth = createMcpAuthProvider({ serverUrl: server.url, store, settings: () => ({}), clientName: CLIENT_NAME, onChallenge });
  const client = new McpClient({ name: "exp-code", version: "1", requestTimeoutMs: 15_000 });
  const transport = new StreamableHttpTransport({ url: server.url, authProvider: auth,
    fetch: (url, init) => {
      // The transport uses DELETE with its own short timeout to close a cancelled session.
      const signals = [AbortSignal.timeout(30_000)];
      if (init?.method !== "DELETE") signals.push(signal);
      if (init?.signal) signals.push(init.signal);
      return fetcher(url, { ...init, redirect: "error", signal: AbortSignal.any(signals) });
    },
    openGetStream: false, maxMessageBytes: 2_000_000 });
  const close = async () => { await client.close().catch(() => {}); await auth.settled(); };
  const remote = new Map<string, { wireName: string; readOnly: boolean }>();
  try {
    await client.connect(transport);
    const listed = await client.listTools({ signal });
    const tools: HostTool[] = [];
    for (const tool of listed) {
      if (typeof tool.name !== "string" || !tool.name) continue;
      const name = createMcpToolName(server.id, tool.name, taken => remote.has(taken));
      const summary = [tool.title, tool.description].filter(Boolean).join(": ") || tool.name;
      const description = summary.length > DESCRIPTION_LIMIT ? summary.slice(0, DESCRIPTION_LIMIT) + "..." : summary;
      const readOnly = tool.annotations?.readOnlyHint === true;
      remote.set(name, { wireName: tool.name, readOnly });
      tools.push({ name, description: `[${server.name}] ${description}`, schema: normalizeMcpInputSchema(tool.inputSchema ?? {}), readOnly });
    }
    if (!tools.length) throw new Error(`${server.name} did not offer any tools to this account.`);
    return { tools, close, async call(name, args, callSignal, confirm) {
      const tool = remote.get(name);
      if (!tool || !args || typeof args !== "object" || Array.isArray(args)) throw new Error("This connector action is unavailable.");
      const active = AbortSignal.any([signal, callSignal]);
      const approval = AbortSignal.any([active, authorization]);
      approval.throwIfAborted();
      if (Buffer.byteLength(JSON.stringify(args), "utf8") > REQUEST_LIMIT) throw new Error("This connector request is too long. Split it into smaller requests.");
      const approved = await confirm({ provider: server.id, providerName: server.name, account: connection.label, tool: tool.wireName, arguments: args, connectionId: connection.connectionId }, approval);
      approval.throwIfAborted();
      if (!approved) throw new Error("The user declined this tool request.");
      const result = await client.callTool(tool.wireName, args, { signal: active, timeoutMs: 60_000 }).catch(error => {
        if (needsSignIn(error)) throw new Error(`Reconnect ${server.name} in Settings → Connectors to keep using it.`);
        if (error instanceof McpHttpError) throw new Error(`${server.name} returned HTTP ${error.status}. Check your access in Settings before retrying.`);
        if (!tool.readOnly) throw new Error("Delivery could not be confirmed. Check the destination before trying again.");
        throw error;
      });
      const output = toLlmContent(result).flatMap(item => item.type === "text" ? [item.text] : []).join("\n") || JSON.stringify(result.structuredContent ?? {});
      const text = output.length > OUTPUT_LIMIT ? output.slice(0, OUTPUT_LIMIT) + "\n[Connector output truncated]" : output;
      if (result.isError) throw new Error("Provider reported an error: " + text);
      return text;
    } };
  } catch (error) {
    await close();
    if (error instanceof McpHttpError) throw new Error(`${server.name} refused this connection (HTTP ${error.status}). Check the URL and your access, then reconnect.`);
    throw error;
  }
}
