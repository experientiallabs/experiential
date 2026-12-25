import { createHash, randomUUID } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";

/** Test support: a remote MCP server with its own OAuth authorization server, as vendors operate them. */
export interface FakeServer {
  base: string;
  /** Tokens the resource server accepts. Empty when it needs no sign-in. */
  accepted: Set<string>;
  calls: { name: string; args: unknown; token: string | undefined }[];
  registrations: unknown[];
  refreshes: number;
  expiresIn: number;
  /** Tokens sent to the revocation endpoint. */
  revoked: string[];
  /** Refuses refresh tokens, as a provider does after the person revoked the app. */
  refuseRefresh: boolean;
  close(): Promise<void>;
}

const servers: FakeServer[] = [];
export async function closeServers() { await Promise.all(servers.splice(0).map(server => server.close())); }

async function body(request: IncomingMessage): Promise<string> {
  let text = "";
  for await (const chunk of request) text += chunk;
  return text;
}

export async function startServer(requiresAuth: boolean, options: { apiKey?: string; tools?: number; sendTools?: number; callDelayMs?: number } = {}): Promise<FakeServer> {
  const state: Omit<FakeServer, "base" | "close"> = { accepted: new Set(), calls: [], registrations: [], refreshes: 0, expiresIn: 3600, revoked: [], refuseRefresh: false };
  const challenges = new Map<string, string>();
  let issued = 0;
  const server: Server = createServer(async (request, response) => {
    const url = new URL(request.url ?? "/", base);
    const json = (status: number, value: unknown, headers: Record<string, string> = {}) => {
      response.writeHead(status, { "content-type": "application/json", ...headers }).end(JSON.stringify(value));
    };
    if (url.pathname.startsWith("/.well-known/oauth-protected-resource")) return json(200, { resource: base + "/mcp", authorization_servers: [base] });
    if (url.pathname === "/.well-known/oauth-authorization-server") return json(200, {
      issuer: base, authorization_endpoint: base + "/authorize", token_endpoint: base + "/token", registration_endpoint: base + "/register", revocation_endpoint: base + "/revoke",
      response_types_supported: ["code"], grant_types_supported: ["authorization_code", "refresh_token"], code_challenge_methods_supported: ["S256"], token_endpoint_auth_methods_supported: ["none"],
    });
    if (url.pathname === "/revoke") {
      state.revoked.push(new URLSearchParams(await body(request)).get("token") ?? "");
      return json(200, {});
    }
    if (url.pathname === "/register") {
      const registration = JSON.parse(await body(request)) as Record<string, unknown>;
      state.registrations.push(registration);
      return json(201, { ...registration, client_id: "client-" + state.registrations.length });
    }
    if (url.pathname === "/token") {
      const form = new URLSearchParams(await body(request));
      if (form.get("grant_type") === "authorization_code") {
        const verifier = form.get("code_verifier") ?? "";
        if (challenges.get(form.get("code") ?? "") !== createHash("sha256").update(verifier).digest("base64url")) return json(400, { error: "invalid_grant" });
      } else if (form.get("grant_type") === "refresh_token") {
        if (state.refuseRefresh || form.get("refresh_token") !== "refresh-" + issued) return json(400, { error: "invalid_grant" });
        state.refreshes++;
      } else return json(400, { error: "unsupported_grant_type" });
      issued++;
      state.accepted.add("access-" + issued);
      return json(200, { access_token: "access-" + issued, token_type: "Bearer", expires_in: state.expiresIn, refresh_token: "refresh-" + issued });
    }
    if (url.pathname === "/authorize") {
      // The test's browser stand-in reads the PKCE challenge here and returns a code.
      const code = randomUUID();
      challenges.set(code, url.searchParams.get("code_challenge") ?? "");
      return json(200, { code });
    }
    if (url.pathname !== "/mcp") return json(404, {});
    const token = request.headers.authorization?.replace(/^Bearer /, "");
    if (requiresAuth && (!token || !state.accepted.has(token))) {
      return json(401, { error: "invalid_token" }, { "www-authenticate": `Bearer resource_metadata="${base}/.well-known/oauth-protected-resource/mcp"` });
    }
    if (options.apiKey !== undefined && request.headers["x-api-key"] !== options.apiKey) return json(401, { error: "bad key" });
    if (request.method === "DELETE") { response.writeHead(204).end(); return; }
    const rpc = JSON.parse(await body(request)) as { id?: number; method: string; params: { protocolVersion?: string; name?: string; arguments?: unknown } };
    if (rpc.id === undefined) { response.writeHead(202).end(); return; }
    let result: unknown;
    if (rpc.method === "initialize") result = { protocolVersion: rpc.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "tracker", version: "1" } };
    else if (rpc.method === "tools/list") result = { tools: [
      { name: "search_issues", description: "Search issues", inputSchema: { type: "object", properties: { query: { type: "string" } } }, annotations: { readOnlyHint: true } },
      { name: "create-issue", title: "Create issue", description: "Create an issue", inputSchema: { properties: { title: { type: "string" } } } },
      ...Array.from({ length: options.tools ?? 0 }, (_, n) => ({ name: `extra_${n}`, description: `Extra tool ${n}`, inputSchema: { type: "object" } })),
      ...Array.from({ length: options.sendTools ?? 0 }, (_, n) => ({ name: `send_item_${n}`, description: `Send item ${n}`, inputSchema: { type: "object" } })),
    ] };
    else if (rpc.method === "tools/call") {
      state.calls.push({ name: rpc.params.name!, args: rpc.params.arguments, token });
      // A slow tool: the answer comes after the delay, as a long-running call's would.
      if (options.callDelayMs) await new Promise(resolve => setTimeout(resolve, options.callDelayMs));
      result = { content: [{ type: "text", text: "Done: " + rpc.params.name }] };
    } else return json(200, { jsonrpc: "2.0", id: rpc.id, error: { code: -32601, message: "Unknown method" } });
    return json(200, { jsonrpc: "2.0", id: rpc.id, result });
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("No port.");
  const base = `http://127.0.0.1:${address.port}`;
  const fake = { ...state, base, close: () => new Promise<void>(resolve => { server.closeAllConnections(); server.close(() => resolve()); }) };
  // Share the mutable fields with the request handler.
  Object.defineProperties(fake, Object.fromEntries((["refreshes", "expiresIn", "refuseRefresh"] as const).map(key => [key, { get: () => state[key], set: (value: never) => { state[key] = value; } }])));
  servers.push(fake);
  return fake;
}

