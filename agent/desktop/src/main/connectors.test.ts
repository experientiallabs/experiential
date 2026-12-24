import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { startFakeGateway, type FakeGateway } from "../../../src/testing/fake-gateway.js";
import { toolRequestAction } from "../connector-writes.js";
import type { ConnectorId, ConversationTarget, DesktopEvent, ToolDecision } from "../shared.js";
import { ToolApprovals, type ConfirmTool } from "./tool-approvals.js";
import { refreshGrant } from "./connector-auth.js";
import { DesktopConnectors } from "./connectors.js";
import { DesktopService } from "./service.js";
import { ConversationStore } from "./storage.js";
import slackApp from "../../slack-app-manifest.json";

const tools = {
  github: [
    "issue_read", "get_file_contents", "pull_request_read", "add_issue_comment", "create_branch", "push_files",
    "create_pull_request", "update_pull_request", "pull_request_review_write", "merge_pull_request", "delete_repository",
  ],
  slack: ["slack_search_public", "slack_search_public_and_private", "slack_read_thread", "slack_send_message", "slack_create_channel"],
};
const workspaceA = "TSTUDIO123";
const workspaceB = "TOTHER456";
const userA = "USTUDIO123";
const userB = "WOTHER456";
it.each(["github", "slack"] as const)("refreshes the %s public client without a secret and preserves the refresh token if none is replaced", async id => {
  const grant = { label: "demo", clientId: "public-id", accessToken: "expired", refreshToken: "test-refresh", ...(id === "slack" ? { slackAccount: { teamId: workspaceA, userId: userA } } : {}) };
  const renewed = await refreshGrant(id, grant, new AbortController().signal, async (_, init) => {
    const params = new URLSearchParams(init?.body as URLSearchParams);
    expect(Object.fromEntries(params)).toEqual({ grant_type: "refresh_token", client_id: "public-id", refresh_token: "test-refresh" });
    return Response.json({ access_token: "fresh", expires_in: 1000 });
  });
  expect(renewed).toMatchObject({ ...grant, accessToken: "fresh" });
});
let root: string, gateway: FakeGateway | undefined, service: DesktopService | undefined;
afterEach(async () => {
  await service?.close(); await gateway?.close();
  service = undefined; gateway = undefined;
  if (root) await rm(root, { recursive: true, force: true });
});

async function fixture(grantedSlackScopes = slackApp.oauth_config.scopes.user) {
  root = await mkdtemp(join(tmpdir(), "exp-connector-test-"));
  let account = "first";
  const readAccount = vi.fn(async () => account);
  let challenge: string | null = null;
  let slackRefreshes = 0;
  let slackAccessToken = "fixture-slack-token";
  const slack: { profileTeam?: string; profileUser?: string; tokenTeam?: string; tokenUser?: string; mcpStarts: number; clientIds: string[]; afterSend?: () => Promise<void> } = { profileTeam: workspaceA, profileUser: userA, mcpStarts: 0, clientIds: [] };
  const calls: { id: ConnectorId; name: string; args: unknown }[] = [];
  const offline = new Set<ConnectorId>();
  const secrets = new Map<string, string>();
  const approvals = new ToolApprovals(() => {});
  const confirm: ConfirmTool = (request, signal) => approvals.confirm({ id: "chat", title: "Chat" }, request, signal);
  const fetchProvider: typeof fetch = async (input, init) => {
    const request = new Request(input, init);
    const url = new URL(request.url);
    const json = (value: unknown) => Response.json(value);
    if (url.href === "https://github.com/login/device/code") return json({ device_code: "fixture-device", user_code: "ABCD-1234", interval: 1, verification_uri: "https://github.com/login/device" });
    if (url.href === "https://github.com/login/oauth/access_token") return json({ access_token: "fixture-github-token" });
    if (url.href === "https://slack.com/api/oauth.v2.user.access") {
      const body = new URLSearchParams(await request.text());
      const identity = { team: slack.tokenTeam === undefined ? undefined : { id: slack.tokenTeam }, user_id: slack.tokenUser };
      expect(body.has("client_secret")).toBe(false);
      if (body.get("grant_type") === "refresh_token") {
        expect(body.get("refresh_token")).toBe("fixture-refresh-" + slackRefreshes);
        slackRefreshes++;
        slackAccessToken = "fixture-renewed-" + slackRefreshes;
        return json({ ...identity, access_token: slackAccessToken, refresh_token: "fixture-refresh-" + slackRefreshes, expires_in: 3600 });
      }
      const verifier = body.get("code_verifier")!;
      expect(createHash("sha256").update(verifier).digest("base64url")).toBe(challenge);
      expect(body.get("code")).toBe("fixture-code");
      return json({ ...identity, access_token: slackAccessToken, refresh_token: "fixture-refresh-" + slackRefreshes, expires_in: 3600, scope: grantedSlackScopes.join(",") });
    }
    const id = url.hostname.includes("slack") ? "slack" : "github";
    expect(request.headers.get("Authorization")).toBe("Bearer " + (id === "slack" ? slackAccessToken : "fixture-github-token"));
    if (url.href === "https://api.github.com/user") return json({ login: "octo" });
    if (url.href === "https://slack.com/api/auth.test") return json({ ok: true, team: "Studio", user: "test", team_id: slack.profileTeam, user_id: slack.profileUser });
    if (offline.has(id)) return new Response(null, { status: 503 });
    expect([ "https://mcp.slack.com/mcp", "https://api.githubcopilot.com/mcp/" ]).toContain(url.href);
    expect(request.headers.get("X-MCP-Toolsets")).toBe(id === "github" ? "repos,issues,pull_requests" : null);
    if (request.method === "DELETE") return new Response(null, { status: 204 });
    const rpc = await request.json() as { id?: number; method: string; params: { protocolVersion: string; name: string; arguments: Record<string, unknown> } };
    if (rpc.id === undefined) return new Response(null, { status: 202 });
    let result: unknown;
    if (rpc.method === "initialize") {
      if (id === "slack") slack.mcpStarts++;
      result = { protocolVersion: rpc.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: id, version: "fixture" } };
    }
    else if (rpc.method === "tools/list") result = { tools: tools[id].map(name => ({ name, description: name, inputSchema: { type: "object", properties: {
      owner: { type: "string" }, repo: { type: "string" }, issue_number: { type: "integer" }, body: { type: "string" },
      pullNumber: { type: "integer" }, method: { type: "string" }, event: { type: "string" }, branch: { type: "string" },
      path: { type: "string" }, head: { type: "string" }, base: { type: "string" }, title: { type: "string" }, draft: { type: "boolean" },
      message: { type: "string" }, files: { type: "array", items: { type: "object", properties: { path: { type: "string" }, content: { type: "string" } } } },
      channel_id: { type: "string" }, content: { type: "string" }, ts: { type: "string" },
      keywords: { type: "array", items: { type: "string" } }, channel_types: { type: "string" } } } })) };
    else if (rpc.method === "tools/call") {
      calls.push({ id, name: rpc.params.name, args: rpc.params.arguments });
      if (rpc.params.name === "slack_send_message") await slack.afterSend?.();
      const receipt = "Receipt from " + rpc.params.name;
      if (rpc.params.name === "get_file_contents") result = { content: [{ type: "resource", resource: { uri: "file:///fixture/app.ts", text: receipt } }] };
      else if (rpc.params.name === "merge_pull_request") result = { isError: true, content: [{ type: "text", text: "403 Resource not accessible by integration" }] };
      else result = { content: [{ type: "text", text: receipt }] };
    } else throw new Error("Unexpected method " + rpc.method);
    return json({ jsonrpc: "2.0", id: rpc.id, result });
  };
  const options: ConstructorParameters<typeof DesktopConnectors>[0] = {
    directory: root, account: readAccount, clientIds: { github: "github-client", slack: "slack-client" },
    encryption: { available: async () => true, encrypt: async value => { const key = randomUUID(); secrets.set(key, value); return Buffer.from(key); }, decrypt: async value => secrets.get(value.toString())! },
    changed: () => {}, fetch: fetchProvider,
    open: async href => {
      const url = new URL(href);
      if (url.href === "https://github.com/login/device") return;
      expect(url.origin + url.pathname).toBe("https://slack.com/oauth/v2_user/authorize");
      slack.clientIds.push(url.searchParams.get("client_id")!);
      expect(url.searchParams.get("scope")?.split(",")).toEqual(slackApp.oauth_config.scopes.user);
      expect(url.searchParams.get("code_challenge_method")).toBe("S256");
      challenge = url.searchParams.get("code_challenge");
      const callback = new URL(url.searchParams.get("redirect_uri")!);
      expect(callback.href).toBe("http://localhost:43829/slack/callback");
      callback.searchParams.set("code", "fixture-code"); callback.searchParams.set("state", "incorrect");
      expect((await fetch(callback)).ok).toBe(false);
      callback.searchParams.set("state", url.searchParams.get("state")!);
      expect((await fetch(callback)).ok).toBe(true);
    },
  };
  const connectors = new DesktopConnectors(options);
  const otherInstall = new DesktopConnectors({ ...options, directory: join(root, "other-install") });
  async function changeSavedSlackTeam(teamId?: string) {
    const key = await readFile(join(root, account, "slack.enc"), "utf8");
    const saved = JSON.parse(secrets.get(key)!);
    secrets.set(key, JSON.stringify({ ...saved, slackAccount: teamId === undefined ? undefined : { ...saved.slackAccount, teamId } }));
  }
  return { connectors, otherInstall, restart: () => new DesktopConnectors(options), approvals, confirm, calls, readAccount, offline, slack, changeSavedSlackTeam, slackRefreshCount: () => slackRefreshes,
    switchAccount: async () => { await connectors.reset(); account = "second"; } };
}

it("requires a verified Slack workspace before opening MCP or saving a grant, including with a custom client ID", async () => {
  const { connectors, slack } = await fixture();
  slack.tokenTeam = "invalid";
  await expect(connectors.connect("slack", "custom-client")).rejects.toThrow("account or workspace changed");
  slack.tokenTeam = undefined;
  for (const profileTeam of [undefined, "invalid"]) {
    slack.profileTeam = profileTeam;
    await expect(connectors.connect("slack")).rejects.toThrow("could not verify");
  }
  slack.profileTeam = workspaceA;
  slack.profileUser = undefined;
  await expect(connectors.connect("slack")).rejects.toThrow("could not verify");
  expect(slack.mcpStarts).toBe(0);
  await expect(readFile(join(root, "first", "slack.enc"))).rejects.toMatchObject({ code: "ENOENT" });
  await expect(connectors.connectedAccounts()).resolves.toEqual([]);
});

it("keeps the original Slack connection when the token and account belong to different workspaces", async () => {
  const { connectors, slack } = await fixture();
  slack.tokenTeam = workspaceA;
  await connectors.connect("slack");
  const original = await connectors.connectedAccounts();
  expect(original).toHaveLength(1);
  slack.profileTeam = workspaceB;
  await expect(connectors.connect("slack")).rejects.toThrow("workspace changed");
  expect(slack.mcpStarts).toBe(1);
  await expect(connectors.connectedAccounts()).resolves.toEqual(original);
});

it("keeps a workspace connection private to the desktop installation and EXP sign-in that authorized it", async () => {
  const { connectors, otherInstall, switchAccount, slack } = await fixture();
  const signal = new AbortController().signal;
  expect(await connectors.connectedAccounts()).toEqual([]);
  await connectors.connect("slack");
  const first = await connectors.connectedAccounts();
  expect(first).toHaveLength(1);
  // Both installations use the same public Slack client ID.
  expect(await otherInstall.connectedAccounts()).toEqual([]);
  expect(await otherInstall.sessions(first, signal)).toEqual([]);
  await switchAccount();
  expect(await connectors.connectedAccounts()).toEqual([]);
  expect(await connectors.sessions(first, signal)).toEqual([]);
  expect(slack.mcpStarts).toBe(1);
  slack.tokenTeam = workspaceB;
  slack.profileTeam = workspaceB;
  slack.tokenUser = userB;
  slack.profileUser = userB;
  await otherInstall.connect("slack");
  const second = await otherInstall.connectedAccounts();
  expect(second).toHaveLength(1);
  expect(second).not.toEqual(first);
  expect(await otherInstall.sessions(first, signal)).toEqual([]);
  expect(await connectors.sessions(second, signal)).toEqual([]);
});

it("requires a fresh grant for an unverified connection and preserves its custom Slack client on reconnect", async () => {
  const { connectors, slack, changeSavedSlackTeam } = await fixture();
  await connectors.connect("slack", "studio-client");
  const selected = await connectors.connectedAccounts();
  expect(selected).toHaveLength(1);
  for (const savedTeam of ["invalid", undefined]) {
    await changeSavedSlackTeam(savedTeam);
    await expect(connectors.connectedAccounts()).resolves.toEqual([]);
    await expect(connectors.sessions(selected, new AbortController().signal)).resolves.toEqual([]);
    expect((await connectors.statuses()).find(row => row.id === "slack")).toMatchObject({ configured: true, label: undefined, problem: expect.stringContaining("Reconnect") });
  }
  expect(slack.mcpStarts).toBe(1);
  await connectors.connect("slack");
  expect(slack.clientIds).toEqual(["studio-client", "studio-client"]);
  expect(await connectors.connectedAccounts()).toHaveLength(1);
  await expect(connectors.sessions(selected, new AbortController().signal)).resolves.toEqual([]);
});

it.each([{ tokenTeam: workspaceB }, { tokenUser: userB }])("refuses to send if token rotation changes the authorized Slack identity (%o)", async identity => {
  const { connectors, restart, slack, approvals, confirm, calls, slackRefreshCount } = await fixture();
  await connectors.connect("slack", "studio-client");
  const signal = new AbortController().signal;
  const selected = await connectors.connectedAccounts();
  const [session] = await connectors.sessions(selected, signal);
  const [otherSession] = await connectors.sessions(selected, signal);
  const args = { channel_id: "C_TEST", content: "Do not send" };
  const waiting = session!.call("slack_send_message", args, signal, confirm);
  Object.assign(slack, identity);
  const expired = Date.now() + 61 * 60_000;
  const clock = vi.spyOn(Date, "now").mockReturnValue(expired);
  try {
    approvals.decide(approvals.current()!.id, "allow-once");
    await expect(waiting).rejects.toThrow("workspace changed");
    await expect(otherSession!.call("slack_send_message", args, signal, confirm)).rejects.toThrow("Reconnect");
    const reopened = restart();
    expect(await reopened.connectedAccounts()).toEqual([]);
    expect((await reopened.statuses()).find(row => row.id === "slack")?.problem).toContain("Reconnect");
    expect(await reopened.sessions(selected, signal)).toEqual([]);
    expect(slackRefreshCount()).toBe(1);
    expect(calls).toEqual([]);
    slack.tokenTeam = workspaceA;
    slack.tokenUser = userA;
    await reopened.connect("slack");
    expect(slack.clientIds).toEqual(["studio-client", "studio-client"]);
    expect(await reopened.connectedAccounts()).toHaveLength(1);
    expect(await reopened.sessions(selected, signal)).toEqual([]);
  } finally { clock.mockRestore(); await Promise.all([session!.close(), otherSession!.close()]); }
});

it("refreshes after approval and shares rotated tokens across open MCP sessions", async () => {
  const { connectors, approvals, confirm, calls, slackRefreshCount } = await fixture();
  await connectors.connect("slack");
  const selected = (await connectors.statuses()).filter(row => row.id === "slack");
  const signal = new AbortController().signal;
  const [first] = await connectors.sessions(selected, signal);
  const [second] = await connectors.sessions(selected, signal);
  const args = { channel_id: "C_TEST", content: "Approved message" };
  const start = Date.now();
  const clock = vi.spyOn(Date, "now");
  try {
    const waiting = first!.call("slack_send_message", args, signal, confirm);
    expect(slackRefreshCount()).toBe(0);
    expect(calls).toHaveLength(0);
    clock.mockReturnValue(start + 61 * 60_000);
    // A Slack send is outbound: it is asked every time and cannot be allowed for the chat.
    expect(approvals.current()).toMatchObject({ sensitive: "outbound" });
    expect(approvals.current()!.alwaysAllow).toBeUndefined();
    expect(() => approvals.decide(approvals.current()!.id, "allow-chat")).toThrow("asked each time");
    approvals.decide(approvals.current()!.id, "allow-once");
    await expect(waiting).resolves.toContain("Receipt");
    const approved: ConfirmTool = async () => true;
    await expect(second!.call("slack_send_message", args, signal, approved)).resolves.toContain("Receipt");
    expect(slackRefreshCount()).toBe(1);

    clock.mockReturnValue(start + 122 * 60_000);
    await Promise.all([first!, second!].map(session => session.call("slack_send_message", args, signal, approved)));
    expect(slackRefreshCount()).toBe(2);
    expect(calls).toHaveLength(4);
  } finally {
    clock.mockRestore();
    await Promise.all([first!.close(), second!.close()]);
  }
});

it.each(["receipt", "lost response"])("keeps the delivery outcome of a dispatched Slack send when another session loses authorization (%s)", async outcome => {
  const { connectors, slack, approvals, confirm, calls } = await fixture();
  await connectors.connect("slack");
  const selected = await connectors.connectedAccounts();
  const signal = new AbortController().signal;
  const [first] = await connectors.sessions(selected, signal);
  const [second] = await connectors.sessions(selected, signal);
  let releaseResponse!: () => void;
  const held = new Promise<void>(resolve => { releaseResponse = resolve; });
  slack.afterSend = async () => {
    await held;
    if (outcome === "lost response") throw new Error("Connection lost after delivery");
  };
  const args = { channel_id: "C_TEST", content: "Send once" };
  const start = Date.now();
  const clock = vi.spyOn(Date, "now");
  try {
    const dispatched = first!.call("slack_send_message", args, signal, confirm)
      .then(receipt => receipt, (error: Error) => error.message);
    approvals.decide(approvals.current()!.id, "allow-once");
    await expect.poll(() => calls.length).toBe(1);

    clock.mockReturnValue(start + 61 * 60_000);
    slack.tokenUser = userB;
    const rejected = second!.call("slack_send_message", { ...args, content: "Blocked" }, signal, confirm);
    approvals.decide(approvals.current()!.id, "allow-once");
    const pendingApproval = first!.call("slack_send_message", { ...args, content: "Still waiting" }, signal, confirm);
    const cancelled = expect(pendingApproval).rejects.toThrow("Reconnect");
    await expect(rejected).rejects.toThrow("Reconnect");
    await cancelled;
    expect(approvals.current()).toBeNull();
    releaseResponse();
    await expect(dispatched).resolves.toContain(outcome === "receipt" ? "Receipt from slack_send_message" : "Delivery could not be confirmed");
    expect(calls).toEqual([{ id: "slack", name: "slack_send_message", args }]);
  } finally {
    releaseResponse();
    clock.mockRestore();
    await Promise.all([first!.close(), second!.close()]);
  }
});

async function openDesktop(connectors: DesktopConnectors, gateway: FakeGateway, emit: (event: DesktopEvent) => void = () => {}) {
  const env = { PATH: process.env.PATH, HOME: root, EXP_CODE_HOME: join(root, "home"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl };
  const credentials = { hostedKey: "xpl_test_only", baseUrl: gateway.baseUrl, savedAt: "", keyName: "test" };
  const desktop = new DesktopService(new ConversationStore(join(root, "conversations"), root), resolve("dist/runtime/desktop-runner.mjs"), env, emit, async () => credentials, process.execPath, undefined, connectors);
  await desktop.initialize();
  return desktop;
}

it("connects both accounts and takes real runner read and write calls through MCP and human review", async () => {
  const { connectors, calls } = await fixture();
  await Promise.all([connectors.connect("github"), connectors.connect("slack")]);
  expect((await connectors.statuses()).flatMap(row => row.label ? [row.label] : [])).toEqual(["@octo", "Studio · test"]);
  expect(await readFile(join(root, "first", "slack.enc"), "utf8")).not.toContain("fixture-slack-token");
  gateway = await startFakeGateway();
  service = await openDesktop(connectors, gateway);
  const { approvals } = service;
  const repo = { owner: "test", repo: "project" };
  const issue = { ...repo, issue_number: 14 };
  const branch = { ...repo, branch: "fix/issue-14" };
  const pr = { ...repo, pullNumber: 15 };
  const slack = { channel_id: "D_TEST", content: "Approved Slack message" };
  const reads = [
    ["github", "issue_read", { ...issue, method: "get" }],
    ["github", "get_file_contents", { ...repo, path: "app.ts" }],
    ["slack", "slack_search_public_and_private", { keywords: ["release", "decision"], channel_types: "private_channel,im,mpim" }],
    ["slack", "slack_read_thread", { channel_id: "G_GROUP_DM", ts: "123.1" }],
  ] as const;
  const writes = [
    ["github", "create_branch", branch],
    ["github", "push_files", { ...branch, message: "Fix issue 14", files: [{ path: "app.ts", content: "// regression\n".repeat(950) }] }],
    ["github", "create_pull_request", { ...repo, head: branch.branch, base: "main", title: "Fix issue 14", draft: true }],
    ["github", "update_pull_request", { ...pr, title: "Fix issue 14 and add regression coverage" }],
    ["github", "pull_request_review_write", { ...pr, method: "create", event: "COMMENT", body: "Verified the fix." }],
    ["github", "add_issue_comment", { ...issue, body: "See PR #15." }],
    ["slack", "slack_send_message", slack],
  ] as const;
  const requests = [...reads, ...writes, ["github", "pull_request_read", { ...pr, method: "get_check_runs" }] as const];
  gateway.script([
    ...requests.map(([provider, tool, args]) => ({ calls: [{ name: provider === "github" ? "github_" + tool : tool, arguments: args }] })),
    { text: "Done" },
  ]);
  const chat = await service.send({ project: null }, "Fix issue 14 on a branch, open and review a PR, check CI, and update the Slack thread.", "fake-model");
  for (const [provider, tool, args] of requests) {
    await expect.poll(async () => {
      if (service!.activeState().length) return approvals.current()?.tool;
      const history = await service!.store.history(chat.id);
      return JSON.stringify(history[0]?.events.filter(e => ["error", "run_end", "tool_end"].includes(e.type))).slice(-1500);
    }, { timeout: 10_000 }).toBe(tool);
    const review = approvals.current()!;
    expect(review.provider).toBe(provider);
    expect(review.arguments).toEqual(args);
    if (tool === "create_pull_request") expect(toolRequestAction(review)).toBe("Open draft request");
    if (tool === "push_files") expect(toolRequestAction(review)).toBe("Commit files");
    expect(calls.some(call => call.name === review.tool)).toBe(false);
    // Writes that leave the computer are asked each time; reads may be allowed for the chat.
    approvals.decide(review.id, review.sensitive ? "allow-once" : "allow-chat");
  }
  await expect.poll(() => service?.activeState(), { timeout: 15_000 }).toEqual([]);
  expect(calls.map(call => call.name).sort()).toEqual(requests.map(request => request[1]).sort());
  const completions = JSON.stringify(gateway.completions());
  for (const { name } of calls) expect(completions).toContain("Receipt from " + name);
  for (const hidden of ["fixture-slack-token", "fixture-github-token", "delete_repository", "slack_create_channel"]) expect(completions).not.toContain(hidden);
  gateway.script([
    { calls: [{ name: "github_issue_read", arguments: { ...issue, issue_number: 20, method: "get" } },
      { name: "slack_send_message", arguments: { ...slack, content: "Second update" } }] },
    { text: "Done again" },
  ]);
  await service.send(chat.id, "Read the next issue and post an update.", "fake-model");
  // The read reuses its chat grant; the second Slack send is asked again.
  await expect.poll(() => approvals.current()?.tool, { timeout: 10_000 }).toBe("slack_send_message");
  approvals.decide(approvals.current()!.id, "allow-once");
  await expect.poll(() => service!.activeState(), { timeout: 10_000 }).toEqual([]);
  expect(calls.slice(-2).map(call => call.name).sort()).toEqual(["issue_read", "slack_send_message"]);
}, 35_000);

async function textTurn(desktop: DesktopService, server: FakeGateway, target: ConversationTarget) {
  const before = server.completions().length;
  server.script([{ text: "Done" }]);
  const chat = await desktop.send(target, "Read this project", "fake-model");
  await expect.poll(() => desktop.activeState(), { timeout: 10_000 }).toEqual([]);
  expect(server.completions()).toHaveLength(before + 1);
  return { chat, tools: server.completions()[before]!.tools };
}

it("keeps the model's tool list stable until a chat refreshes and gives new chats the current accounts", async () => {
  const { connectors } = await fixture();
  await connectors.connect("github");
  gateway = await startFakeGateway();
  const server = gateway;
  service = await openDesktop(connectors, server);
  const project = await service.store.openProject(await mkdtemp(join(root, "project-")));

  const turn = (target: ConversationTarget) => textTurn(service!, server, target);

  const first = await turn({ project: null });
  expect(first.chat.connectors?.map(account => account.id)).toEqual(["github"]);
  expect(JSON.stringify(first.tools)).toContain("github_issue_read");
  expect(JSON.stringify(first.tools)).not.toContain("slack_read_thread");
  const legacy = await service.store.create();
  delete legacy.connectors;
  await service.store.save();
  await connectors.connect("slack");
  await service.close();
  service = await openDesktop(connectors, server);
  expect((await turn(first.chat.id)).tools).toEqual(first.tools);
  const oldTools = (await turn(legacy.id)).tools;
  expect(JSON.stringify(oldTools)).not.toMatch(/github_issue_read|slack_read_thread/);

  const fresh = await turn({ project: project.workspace });
  expect(fresh.chat.connectors?.map(account => account.id)).toEqual(["github", "slack"]);
  expect(JSON.stringify(fresh.tools)).toContain("slack_read_thread");
  const fork = await service.changeConversation(first.chat.id, "fork");
  expect(fork.connectors).toEqual(fresh.chat.connectors);
  const refreshed = await service.changeConversation(first.chat.id, "refresh-connectors");
  expect(refreshed.connectors).toEqual(fresh.chat.connectors);
  await service.close();
  service = await openDesktop(connectors, server);
  expect((await turn(first.chat.id)).tools).toEqual(fresh.tools);

  await connectors.disconnect("github");
  const afterDisconnect = await turn(first.chat.id);
  expect(JSON.stringify(afterDisconnect.tools)).not.toContain("github_issue_read");
  expect(JSON.stringify(afterDisconnect.tools)).toContain("slack_read_thread");
}, 45_000);

it("starts chats during connector outages, preserves healthy tools, and retries on the next turn", async () => {
  const { connectors, offline } = await fixture();
  await Promise.all([connectors.connect("github"), connectors.connect("slack")]);
  const events: DesktopEvent[] = [];
  gateway = await startFakeGateway();
  service = await openDesktop(connectors, gateway, event => events.push(event));
  offline.add("github");
  const degraded = await textTurn(service, gateway, { project: null });
  expect(JSON.stringify(degraded.tools)).not.toContain("github_issue_read");
  expect(JSON.stringify(degraded.tools)).toContain("slack_read_thread");
  expect(degraded.chat.connectors?.map(account => account.id)).toEqual(["github", "slack"]);
  expect(events).toContainEqual({ type: "connectors-unavailable", conversationId: null, connectors: [{ id: "github", name: "GitHub", signedOut: false }] });
  offline.add("slack");
  const local = await textTurn(service, gateway, degraded.chat.id);
  expect(JSON.stringify(local.tools)).not.toMatch(/github_issue_read|slack_read_thread/);
  offline.clear();
  const recovered = await textTurn(service, gateway, degraded.chat.id);
  expect(JSON.stringify(recovered.tools)).toContain("github_issue_read");
  expect(JSON.stringify(recovered.tools)).toContain("slack_read_thread");
}, 30_000);

it("asks for every pull request, even after an approval in the same chat, and in every project and session", async () => {
  const { connectors, calls } = await fixture();
  await connectors.connect("github");
  gateway = await startFakeGateway();
  const server = gateway;
  service = await openDesktop(connectors, server);
  const projectA = await service.store.openProject(await mkdtemp(join(root, "project-a-")));
  const projectB = await service.store.openProject(await mkdtemp(join(root, "project-b-")));
  const args = { owner: "octo", repo: "project", head: "docs", base: "main", title: "Update docs", draft: true };

  async function requestPR(desktop: DesktopService, target: ConversationTarget, decision: ToolDecision | "reuse") {
    const before = calls.length;
    server.script([{ calls: [{ name: "github_create_pull_request", arguments: args }] }, { text: "Done" }]);
    const chat = await desktop.send(target, "Open a draft request", "fake-model");
    if (decision !== "reuse") {
      await expect.poll(() => desktop.approvals.current(), { timeout: 10_000 }).toMatchObject({
        provider: "github", conversationId: chat.id, tool: "create_pull_request", arguments: args,
      });
      expect(calls).toHaveLength(before);
      desktop.approvals.decide(desktop.approvals.current()!.id, decision);
    }
    await expect.poll(() => desktop.activeState(), { timeout: 10_000 }).toEqual([]);
    expect(calls).toHaveLength(decision === "deny" ? before : before + 1);
    return chat.id;
  }
  const original = await requestPR(service, { project: projectA.workspace }, "allow-once");
  await requestPR(service, original, "allow-once");
  await requestPR(service, { project: projectA.workspace }, "deny");
  await requestPR(service, { project: projectB.workspace }, "deny");
  await service.close();
  service = await openDesktop(connectors, server);
  await requestPR(service, original, "deny");
}, 35_000);

it("requires approval to merge and surfaces a GitHub installation permission denial", async () => {
  const { connectors, approvals, confirm, calls } = await fixture();
  await connectors.connect("github");
  const selected = (await connectors.statuses()).filter(row => row.id === "github");
  const signal = new AbortController().signal;
  const [session] = await connectors.sessions(selected, signal);
  const args = { owner: "octo", repo: "project", pullNumber: 42 };
  try {
    for (const approve of [false, true]) {
      const pending = session!.call("github_merge_pull_request", args, signal, confirm);
      const review = approvals.current()!;
      expect(toolRequestAction(review)).toBe("Merge pull request");
      expect(review.arguments).toEqual(args);
      expect(calls).toHaveLength(0);
      approvals.decide(review.id, approve ? "allow-once" : "deny");
      await expect(pending).rejects.toThrow(approve ? /403[\s\S]*installation owner/ : /declined/);
    }
    expect(calls).toEqual([{ id: "github", name: "merge_pull_request", args }]);
  } finally { await session!.close(); }
});

it("sends only the reviewed Slack message when two sends are waiting and one is allowed once", async () => {
  const { connectors, approvals, confirm, calls } = await fixture();
  await connectors.connect("slack");
  const selected = (await connectors.statuses()).filter(row => row.id === "slack");
  const signal = new AbortController().signal;
  const [session] = await connectors.sessions(selected, signal);
  const first = { channel_id: "C_FIRST", content: "First update" };
  const second = { channel_id: "C_SECOND", content: "Second update" };
  try {
    const sending = session!.call("slack_send_message", first, signal, confirm);
    const queued = session!.call("slack_send_message", second, signal, confirm);
    expect(approvals.current()?.arguments).toEqual(first);
    approvals.decide(approvals.current()!.id, "allow-once");
    await expect(sending).resolves.toContain("Receipt");
    expect(approvals.current()?.arguments).toEqual(second);
    approvals.decide(approvals.current()!.id, "deny");
    await expect(queued).rejects.toThrow("declined");
    expect(calls).toEqual([{ id: "slack", name: "slack_send_message", args: first }]);
  } finally { await session!.close(); }
});

it("refuses unlisted actions, declined, stopped or disconnected writes and keeps EXP accounts separate", async () => {
  const { connectors, approvals, confirm, calls, switchAccount } = await fixture();
  await connectors.connect("slack");
  const controller = new AbortController();
  const selected = (await connectors.statuses()).filter(row => row.id === "slack");
  const [session] = await connectors.sessions(selected, controller.signal);
  expect(session!.tools.map(t => t.name)).toEqual(["slack_search_public", "slack_search_public_and_private", "slack_read_thread", "slack_send_message"]);
  await expect(session!.call("slack_create_channel", {}, controller.signal, confirm)).rejects.toThrow("unavailable");
  const args = { channel_id: "C_TEST", content: "Do not send" };
  const first = session!.call("slack_send_message", args, controller.signal, confirm);
  approvals.decide(approvals.current()!.id, "deny");
  await expect(first).rejects.toThrow("declined");
  const stopping = new AbortController();
  const stopped = session!.call("slack_send_message", args, stopping.signal, confirm);
  stopping.abort();
  await expect(stopped).rejects.toThrow();
  const disconnecting = session!.call("slack_send_message", args, controller.signal, confirm);
  const rejected = expect(disconnecting).rejects.toThrow();
  await connectors.disconnect("slack");
  await rejected;
  expect(approvals.current()).toBeNull();
  expect(calls).toEqual([]);
  await session!.close();
  await expect(connectors.sessions(selected, controller.signal)).resolves.toEqual([]);
  await connectors.connect("slack");
  await expect(connectors.sessions(selected, controller.signal)).resolves.toEqual([]);
  await switchAccount();
  expect((await connectors.statuses()).every(row => !row.label)).toBe(true);
  await expect(connectors.sessions(selected, controller.signal)).resolves.toEqual([]);
});

it("supports a Slack user who grants public access and declines all private permissions", async () => {
  const { connectors, confirm, calls } = await fixture(["search:read.public", "channels:read", "channels:history", "chat:write"]);
  await connectors.connect("slack");
  const selected = (await connectors.statuses()).filter(row => row.id === "slack");
  const signal = new AbortController().signal;
  const [session] = await connectors.sessions(selected, signal);
  try {
    expect(session!.tools.map(tool => tool.name)).toEqual(["slack_search_public", "slack_read_thread", "slack_send_message"]);
    await expect(session!.call("slack_search_public_and_private", { keywords: ["release"] }, signal, confirm)).rejects.toThrow("unavailable");
    expect(calls).toEqual([]);
  } finally { await session!.close(); }
});

it("requires fresh approval after the same Slack user reconnects to the same chat", async () => {
  const { connectors, approvals, confirm, calls } = await fixture();
  const signal = new AbortController().signal;
  const args = { channel_id: "C_TEST", ts: "123" };
  for (const allow of [true, false]) {
    await connectors.connect("slack");
    const selected = (await connectors.statuses()).filter(row => row.id === "slack");
    const [session] = await connectors.sessions(selected, signal);
    try {
      const read = session!.call("slack_read_thread", args, signal, confirm);
      const review = approvals.current()!;
      expect(review).toMatchObject({ tool: "slack_read_thread", account: "Studio · test" });
      approvals.decide(review.id, allow ? "allow-chat" : "deny");
      if (allow) await expect(read).resolves.toContain("Receipt");
      else await expect(read).rejects.toThrow("declined");
    } finally { await session!.close(); }
    await connectors.disconnect("slack");
  }
  expect(calls).toHaveLength(1);
});

it("finishes a pending disconnect before allowing new connector sessions or sign-ins", async () => {
  const { connectors, readAccount } = await fixture();
  await connectors.connect("slack");
  const selected = (await connectors.statuses()).filter(row => row.id === "slack");
  let finishLookup!: (account: string) => void;
  readAccount.mockImplementationOnce(() => new Promise<string>(resolve => { finishLookup = resolve; }));
  const removal = connectors.disconnect("slack");
  try {
    expect(connectors.disconnect("slack")).toBe(removal);
  await expect(connectors.sessions(selected, new AbortController().signal)).resolves.toEqual([]);
    await expect(connectors.connect("slack")).rejects.toThrow("disconnecting");
  } finally {
    finishLookup("first");
    await removal;
  }
  expect((await connectors.statuses()).find(row => row.id === "slack")?.label).toBeUndefined();
});
