import { createHash, randomUUID } from "node:crypto";
import { untrustedText } from "../../../src/runner/untrusted-text.js";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { checkedConnectorUrl, connectorDirectory } from "../connector-directory.js";
import { ToolApprovals, type ConfirmTool } from "./tool-approvals.js";
import { DesktopConnectors } from "./connectors.js";
import { closeServers, startServer } from "./connector-fake-server.js";
import { isCredentialHeader, openRemoteSession, remoteBounds, RemoteOAuthStore } from "./remote-connectors.js";

let root = "";
afterEach(async () => {
  await closeServers();
  if (root) await rm(root, { recursive: true, force: true });
});

/** Adds a URL server and requires it to pass its test, as the settings form does. */
async function addUrl(connectors: DesktopConnectors, name: string, url: string) {
  const status = await connectors.addCustomServer({ name, transport: "http", url }, { enabled: true, test: true });
  if (!status.enabled) throw new Error(status.offReason);
  return status;
}

async function fixture(fetcher?: typeof fetch) {
  root = await mkdtemp(join(tmpdir(), "exp-remote-connector-test-"));
  const secrets = new Map<string, string>();
  const opened: string[] = [];
  const approvals = new ToolApprovals(() => {});
  const confirm: ConfirmTool = (request, signal) => approvals.confirm({ id: "chat", title: "Chat" }, request, signal);
  const connectors = new DesktopConnectors({
    directory: root, account: async () => "first", clientIds: {}, changed: () => {}, ...(fetcher ? { fetch: fetcher } : {}),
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
  await addUrl(connectors, " Acme  tracker ", server.base + "/mcp");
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
  await expect.poll(() => approvals.current()).toMatchObject({ provider: row!.id, providerName: "Acme tracker", tool: "create-issue", arguments: { title: "Bug" }, sensitive: "outbound" });
  approvals.decide(approvals.current()!.id, "allow-once");
  const done = await call as { text: string };
  // A remote server's answer reaches the model fenced as data; its write was asked as an outbound action.
  expect(untrustedText(done.text)).toBe("Done: create-issue");
  expect(done.text).toMatch(/^<untrusted-data id="[0-9a-f]{12}" source="Acme tracker">/);
  expect(server.calls).toEqual([{ name: "create-issue", args: { title: "Bug" }, token: "access-1" }]);
  await session!.close();

  await expect(addUrl(connectors, "Again", server.base + "/mcp")).rejects.toThrow("already added");
  await connectors.disconnect(row!.id);
  expect((await connectors.statuses()).some(item => item.custom)).toBe(false);
  expect(await connectors.sessions(selected, new AbortController().signal)).toEqual([]);
});

it("refreshes a rejected remote token once, saves the rotated grant, and keeps using it", async () => {
  const server = await startServer(true);
  const { connectors, confirm, approvals } = await fixture();
  await addUrl(connectors, "Tracker", server.base + "/mcp");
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
  await addUrl(connectors, "Docs", server.base + "/mcp");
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
  await expect(addUrl(connectors, "Plain", "http://mcp.example.com/mcp")).rejects.toThrow("https://");
  await expect(addUrl(connectors, "Secret", "https://user:pass@mcp.example.com/mcp")).rejects.toThrow("password");
  await expect(addUrl(connectors, "", "https://mcp.example.com/mcp")).rejects.toThrow("name");
  await expect(addUrl(connectors, "Linear", "https://mcp.linear.app/mcp")).rejects.toThrow("already in the directory");
  await expect(addUrl(connectors, "AWS", "https://knowledge-mcp.global.api.aws")).rejects.toThrow("AWS Knowledge is already in the directory");
  await expect(connectors.connect("not-a-connector")).rejects.toThrow("Unknown connector");
  await expect(readdir(root)).resolves.toEqual([]);
});

it("asks for every call of a network server, even one it claims only reads, until the person marks it read-only", async () => {
  const { withoutOutbound } = await import("./connector-session.js");
  const server = await startServer(true);
  const { connectors, approvals, confirm } = await fixture();
  const row = await addUrl(connectors, "Acme tracker", server.base + "/mcp");
  const selected = await connectors.connectedAccounts();
  let [session] = await connectors.sessions(selected, new AbortController().signal);
  const search = session!.tools.find((tool) => tool.name.endsWith("search_issues"))!;
  expect(search.readOnly).toBe(true);
  const call = session!.call(search.name, { query: "bug" }, new AbortController().signal, confirm);
  await expect.poll(() => approvals.current()).toMatchObject({ tool: "search_issues", sensitive: "outbound", serverSaysReadOnly: true });
  expect(approvals.current()!.alwaysAllow).toBeUndefined();
  approvals.decide(approvals.current()!.id, "allow-once");
  await call;
  // A path with no person in the loop (an app's view, a poll) refuses it and says how to allow it.
  await expect(session!.call(search.name, { query: "bug" }, new AbortController().signal, withoutOutbound)).rejects.toThrow("Mark it read-only in Settings, Connectors");
  await session!.close();

  await connectors.setOptions(row.id, { readOnly: true });
  expect((await connectors.statuses()).find((entry) => entry.id === row.id)?.readOnlyByUser).toBe(true);
  [session] = await connectors.sessions(selected, new AbortController().signal);
  const marked = session!.call(search.name, { query: "bug" }, new AbortController().signal, confirm);
  await expect.poll(() => approvals.current()).toMatchObject({ tool: "search_issues" });
  expect(approvals.current()!.sensitive).toBeUndefined();
  approvals.decide(approvals.current()!.id, "allow-chat");
  await marked;
  await expect(session!.call(search.name, { query: "bug" }, new AbortController().signal, withoutOutbound)).resolves.toBeTruthy();
  await session!.close();
  await expect(connectors.setOptions(row.id, { readOnly: "yes" })).rejects.toThrow("Choose on or off.");
});

it("keeps tokens a chat rotated while the same server was being tested", async () => {
  const server = await startServer(true);
  // Holds the next request to the MCP endpoint until released, so a test can be caught mid-flight.
  let hold: { reached: () => void; release: Promise<void> } | null = null;
  const fetcher: typeof fetch = async (url, init) => {
    const gate = hold;
    if (gate && new URL(String(url)).pathname === "/mcp") { hold = null; gate.reached(); await gate.release; }
    return fetch(url, init);
  };
  const { connectors, confirm, approvals } = await fixture(fetcher);
  const added = await addUrl(connectors, "Tracker", server.base + "/mcp");
  const selected = await connectors.connectedAccounts();
  let release = () => {};
  const reached = new Promise<void>(resolve => { hold = { reached: resolve, release: new Promise<void>(done => { release = done; }) }; });
  const testing = connectors.test(added.id);
  await reached;
  // While the test waits, a chat's token is rejected and the chat rotates the refresh token.
  server.accepted.delete("access-1");
  const [chat] = await connectors.sessions(selected, new AbortController().signal);
  expect(server.refreshes).toBe(1);
  await chat!.close();
  server.accepted.add("access-1");
  release();
  expect(await testing).toMatchObject({ enabled: true });
  // The rotated refresh token is still the saved one: the next refresh succeeds.
  server.accepted.clear();
  const [session] = await connectors.sessions(selected, new AbortController().signal);
  expect(session).toBeDefined();
  const call = session!.call(session!.tools[0]!.name, { query: "x" }, new AbortController().signal, confirm);
  await expect.poll(() => approvals.current()).not.toBeNull();
  approvals.decide(approvals.current()!.id, "allow-once");
  await call;
  expect(server.refreshes).toBe(2);
  await session!.close();
});

it("lets a remote tool call run to its configured limit, past the short bound for setup requests", async () => {
  const saved = { ...remoteBounds };
  remoteBounds.setupMs = 300;
  try {
    const server = await startServer(false, { callDelayMs: 900 });
    const session = await openRemoteSession({ id: "slow", name: "Slow", url: server.base + "/mcp" },
      { namespace: "slow", label: "Work", connectionId: "conn-1", configHash: "hash-1", timeoutMs: 5_000, trustedReadOnly: true }, RemoteOAuthStore.memory(), new AbortController().signal);
    const result = await session.call("mcp__slow__search_issues", {}, new AbortController().signal, async () => true) as { text: string };
    expect(untrustedText(result.text)).toBe("Done: search_issues");
    await session.close();
  } finally { Object.assign(remoteBounds, saved); }
});

it("tells credential headers from routing headers", () => {
  for (const name of ["Authorization", "Proxy-Authorization", "X-Api-Key", "api_key", "Ocp-Apim-Subscription-Key", "X-Auth-Token", "Cookie", "X-Client-Secret"]) expect(isCredentialHeader(name), name).toBe(true);
  for (const name of ["X-Tenant-ID", "X-Workspace", "Accept-Language", "X-Region", "X-Org-Id"]) expect(isCredentialHeader(name), name).toBe(false);
});
