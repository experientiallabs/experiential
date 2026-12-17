import { createHash, randomUUID } from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { checkedConnectorUrl, connectorDirectory } from "../connector-directory.js";
import { ToolApprovals, type ConfirmTool } from "./tool-approvals.js";
import { DesktopConnectors } from "./connectors.js";

interface FakeServer {
  base: string;
  /** Tokens the resource server accepts. Empty when it needs no sign-in. */
  accepted: Set<string>;
  calls: { name: string; args: unknown; token: string | undefined }[];
  registrations: unknown[];
  refreshes: number;
  expiresIn: number;
  close(): Promise<void>;
}

let root = "";
const servers: FakeServer[] = [];
afterEach(async () => {
  await Promise.all(servers.splice(0).map(server => server.close()));
  if (root) await rm(root, { recursive: true, force: true });
});

async function body(request: IncomingMessage): Promise<string> {
  let text = "";
  for await (const chunk of request) text += chunk;
  return text;
}

/** A remote MCP server with its own OAuth authorization server, as vendors operate them. */
async function startServer(requiresAuth: boolean): Promise<FakeServer> {
  const state: Omit<FakeServer, "base" | "close"> = { accepted: new Set(), calls: [], registrations: [], refreshes: 0, expiresIn: 3600 };
  const challenges = new Map<string, string>();
  let issued = 0;
  const server: Server = createServer(async (request, response) => {
    const url = new URL(request.url ?? "/", base);
    const json = (status: number, value: unknown, headers: Record<string, string> = {}) => {
      response.writeHead(status, { "content-type": "application/json", ...headers }).end(JSON.stringify(value));
    };
    if (url.pathname.startsWith("/.well-known/oauth-protected-resource")) return json(200, { resource: base + "/mcp", authorization_servers: [base] });
    if (url.pathname === "/.well-known/oauth-authorization-server") return json(200, {
      issuer: base, authorization_endpoint: base + "/authorize", token_endpoint: base + "/token", registration_endpoint: base + "/register",
      response_types_supported: ["code"], grant_types_supported: ["authorization_code", "refresh_token"], code_challenge_methods_supported: ["S256"], token_endpoint_auth_methods_supported: ["none"],
    });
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
        if (form.get("refresh_token") !== "refresh-" + issued) return json(400, { error: "invalid_grant" });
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
    if (request.method === "DELETE") { response.writeHead(204).end(); return; }
    const rpc = JSON.parse(await body(request)) as { id?: number; method: string; params: { protocolVersion?: string; name?: string; arguments?: unknown } };
    if (rpc.id === undefined) { response.writeHead(202).end(); return; }
    let result: unknown;
    if (rpc.method === "initialize") result = { protocolVersion: rpc.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "tracker", version: "1" } };
    else if (rpc.method === "tools/list") result = { tools: [
      { name: "search_issues", description: "Search issues", inputSchema: { type: "object", properties: { query: { type: "string" } } }, annotations: { readOnlyHint: true } },
      { name: "create-issue", title: "Create issue", description: "Create an issue", inputSchema: { properties: { title: { type: "string" } } } },
    ] };
    else if (rpc.method === "tools/call") {
      state.calls.push({ name: rpc.params.name!, args: rpc.params.arguments, token });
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
  Object.defineProperties(fake, Object.fromEntries((["refreshes", "expiresIn"] as const).map(key => [key, { get: () => state[key], set: (value: number) => { state[key] = value; } }])));
  servers.push(fake);
  return fake;
}

async function fixture() {
  root = await mkdtemp(join(tmpdir(), "exp-remote-connector-test-"));
  const secrets = new Map<string, string>();
  const opened: string[] = [];
  const approvals = new ToolApprovals(() => {});
  const confirm: ConfirmTool = (request, signal) => approvals.confirm({ id: "chat", title: "Chat" }, request, signal);
  const connectors = new DesktopConnectors({
    directory: root, account: async () => "first", clientIds: {}, changed: () => {},
    encryption: { available: async () => true, encrypt: async value => { const key = randomUUID(); secrets.set(key, value); return Buffer.from(key); }, decrypt: async value => secrets.get(value.toString())! },
    // The browser stand-in: approve at the authorization server, then follow its redirect to the loopback callback.
    open: async href => {
      opened.push(href);
      const authorize = new URL(href);
      const { code } = await (await fetch(authorize)).json() as { code: string };
      const callback = new URL(authorize.searchParams.get("redirect_uri")!);
      callback.searchParams.set("code", code);
      callback.searchParams.set("state", authorize.searchParams.get("state")!);
      expect((await fetch(callback)).ok).toBe(true);
    },
  });
  return { connectors, opened, approvals, confirm };
}

it("signs in to a custom remote MCP server with dynamic registration and PKCE, then exposes its tools behind chat approval", async () => {
  const server = await startServer(true);
  const { connectors, opened, approvals, confirm } = await fixture();
  await connectors.addCustom(" Acme  tracker ", server.base + "/mcp");
  expect(opened).toHaveLength(1);
  expect(new URL(opened[0]!).searchParams.get("code_challenge_method")).toBe("S256");
  expect(server.registrations).toMatchObject([{ client_name: "exp-code", redirect_uris: [expect.stringMatching(/^http:\/\/127\.0\.0\.1:\d+\/callback$/)] }]);
  const row = (await connectors.statuses()).find(item => item.custom);
  expect(row).toMatchObject({ name: "Acme tracker", kind: "remote", url: server.base + "/mcp", label: "127.0.0.1:" + new URL(server.base).port, configured: true });
  const selected = await connectors.connectedAccounts();
  expect(selected).toEqual([{ id: row!.id, connectionId: row!.connectionId }]);

  const [session] = await connectors.sessions(selected, new AbortController().signal);
  expect(session!.tools.map(tool => [tool.name, tool.readOnly])).toEqual([
    [`mcp__${row!.id.replace("-", "_")}__search_issues`, true], [`mcp__${row!.id.replace("-", "_")}__create_issue`, false],
  ]);
  expect(session!.tools[1]!.description).toBe("[Acme tracker] Create issue: Create an issue");
  expect(session!.tools[1]!.schema).toMatchObject({ type: "object" });
  const call = session!.call(session!.tools[1]!.name, { title: "Bug" }, new AbortController().signal, confirm);
  await expect.poll(() => approvals.current()).toMatchObject({ provider: row!.id, providerName: "Acme tracker", tool: "create-issue", arguments: { title: "Bug" } });
  approvals.decide(approvals.current()!.id, "allow-once");
  await expect(call).resolves.toBe("Done: create-issue");
  expect(server.calls).toEqual([{ name: "create-issue", args: { title: "Bug" }, token: "access-1" }]);
  await session!.close();

  await expect(connectors.addCustom("Again", server.base + "/mcp")).rejects.toThrow("already added");
  await connectors.disconnect(row!.id);
  expect((await connectors.statuses()).some(item => item.custom)).toBe(false);
  expect(await connectors.sessions(selected, new AbortController().signal)).toEqual([]);
});

it("refreshes a rejected remote token once, saves the rotated grant, and keeps using it", async () => {
  const server = await startServer(true);
  const { connectors, confirm, approvals } = await fixture();
  await connectors.addCustom("Tracker", server.base + "/mcp");
  const selected = await connectors.connectedAccounts();
  for (const expected of ["access-2", "access-3"]) {
    // The server revokes the current access token, so the next request gets a 401 and refreshes.
    server.accepted.clear();
    const [session] = await connectors.sessions(selected, new AbortController().signal);
    const call = session!.call(session!.tools[0]!.name, { query: "x" }, new AbortController().signal, confirm);
    await expect.poll(() => approvals.current()).not.toBeNull();
    approvals.decide(approvals.current()!.id, "allow-once");
    await call;
    expect(server.calls.at(-1)?.token).toBe(expected);
    await session!.close();
  }
  // Each run refreshed with the refresh token the previous run saved.
  expect(server.refreshes).toBe(2);
});

it("connects a server that needs no sign-in without opening the browser", async () => {
  const server = await startServer(false);
  const { connectors, opened } = await fixture();
  await connectors.addCustom("Docs", server.base + "/mcp");
  expect(opened).toEqual([]);
  expect(server.registrations).toEqual([]);
  const [session] = await connectors.sessions(await connectors.connectedAccounts(), new AbortController().signal);
  expect(session!.tools).toHaveLength(2);
  await session!.close();
});

it("lists every directory connector and refuses unsafe or duplicate custom URLs before contacting them", async () => {
  const { connectors } = await fixture();
  const rows = await connectors.statuses();
  expect(rows.map(row => row.id)).toEqual(["github", "slack", ...connectorDirectory.map(item => item.id)]);
  expect(new Set(connectorDirectory.map(item => item.id)).size).toBe(connectorDirectory.length);
  const logos = await readFile(new URL("../renderer/assets/connectors/index.ts", import.meta.url), "utf8");
  for (const item of connectorDirectory) {
    expect(new URL(checkedConnectorUrl(item.url)).protocol).toBe("https:");
    expect(logos, item.id + " has a bundled logo").toContain(`"${item.id}": `);
  }
  await expect(connectors.addCustom("Plain", "http://mcp.example.com/mcp")).rejects.toThrow("https://");
  await expect(connectors.addCustom("Secret", "https://user:pass@mcp.example.com/mcp")).rejects.toThrow("password");
  await expect(connectors.addCustom("", "https://mcp.example.com/mcp")).rejects.toThrow("name");
  await expect(connectors.addCustom("Linear", "https://mcp.linear.app/mcp")).rejects.toThrow("already in the directory");
  await expect(connectors.addCustom("AWS", "https://knowledge-mcp.global.api.aws")).rejects.toThrow("AWS Knowledge is already in the directory");
  await expect(connectors.connect("not-a-connector")).rejects.toThrow("Unknown connector");
  await expect(readdir(root)).resolves.toEqual([]);
});
