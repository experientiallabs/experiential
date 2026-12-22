import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer, type ServerResponse } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { idle, launchCrew, MODELS, say, withCrew } from "./crew-chat-helpers.js";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

const STDIO_SERVER = resolve("tests/fixtures/stdio-mcp-server.mjs");
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
type Listed = { function?: { name?: string } };
const listedTools = (body: Record<string, unknown> | undefined) => ((body?.tools ?? []) as Listed[]).map((tool) => tool.function?.name ?? "");

/** Opens the same profile again (a restart): the app on `root` with the saved test credentials. */
async function relaunch(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}

/** Adds an MCP server from the Apps page by pasting its link or setup, and waits for it to be on. */
async function addServer(page: Page, pasted: string, name: string, on: RegExp | string): Promise<void> {
  await openWorkspaceEntry(page, "Apps");
  await page.getByRole("region", { name: "Apps", exact: true }).getByRole("button", { name: "Connect an app…" }).click();
  const panel = page.getByRole("tabpanel", { name: "Connectors" });
  await panel.getByRole("button", { name: "Add custom connector" }).click();
  const form = panel.getByRole("form", { name: "Add an MCP server" });
  await form.getByRole("textbox", { name: /Paste the server's link/ }).fill(pasted);
  await form.getByRole("button", { name: "Add", exact: true }).click();
  await expect(panel.getByRole("list", { name: "Your MCP servers" }).getByRole("listitem").filter({ hasText: name })).toContainText(on, { timeout: 60_000 });
}

/** Gives Nova every custom server; returns the named server's id. */
async function giveNova(page: Page, name: string): Promise<string> {
  return page.evaluate(async (serverName) => {
    const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
    const rows = (await window.desktop.connectors()).filter((row) => row.custom && row.connectionId);
    await window.desktop.crew.setConnectors(nova.id, rows.map((row) => row.id));
    return rows.find((row) => row.name === serverName)!.id;
  }, name);
}

test("Crew proof: a damaged tool selection says so in the Tools tab, and Turn every tool back on fixes it", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-proof-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    app = (await launchCrew(root, gateway)).app;
    await app.close();
    // Setup: the saved roster carries a tool selection that does not read.
    const file = join(root, "app", "crew", "roster.json");
    const roster = JSON.parse(await readFile(file, "utf8")) as { bots: { name: string; extensions?: Record<string, unknown> }[] };
    const nova = roster.bots.find((bot) => bot.name === "Nova")!;
    nova.extensions = { ...nova.extensions, tools: { selection: "garbage" } };
    await writeFile(file, JSON.stringify(roster));
    const reopened = await relaunch(root, gateway);
    app = reopened.app;
    const page = reopened.page;
    await sidebar(page).getByRole("button", { name: /^Nova(,|$)/ }).first().click();
    await openBotSettings(page, "Tools");
    const alert = page.getByRole("alert").filter({ hasText: "This bot's saved tool selection is damaged" });
    await expect(alert).toBeVisible();
    await page.getByRole("button", { name: "Turn every tool back on" }).click();
    await expect(alert).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Turn every tool back on" })).toHaveCount(0);
  } finally { await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
});

test("Crew proof: a 140-tool server is reached through tool search, with at most 128 tools listed", async () => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway) => {
    await addServer(page, JSON.stringify({ mcpServers: { wide: { command: "node", args: [STDIO_SERVER], env: { FIXTURE_TOOLS: "140" } } } }), "wide", /On · 146 tools/);
    await page.keyboard.press("Escape");
    await giveNova(page, "wide");
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ text: "Listed." }]);
    await say(page, "What can you use?");
    await expect(page.getByText("Listed.")).toBeVisible({ timeout: 30_000 });
    const listed = listedTools(gateway.completions().at(-1));
    expect(listed).toEqual(expect.arrayContaining(["search_tools", "describe_tool", "call_tool"]));
    expect(listed.length).toBeLessThanOrEqual(128);
    expect(listed.some((name) => name.endsWith("__item_139"))).toBe(false);
  });
});

test("Crew proof: a tool always allowed for a bot asks again once the server's command changed", async () => {
  test.setTimeout(180_000);
  await withCrew(async (page, gateway) => {
    await addServer(page, `node ${STDIO_SERVER}`, "stdio-mcp-server", "On · 6 tools");
    await page.keyboard.press("Escape");
    const id = await giveNova(page, "stdio-mcp-server");
    const echo = `mcp__${id.replace("-", "_")}__echo`;
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    const review = page.getByRole("region", { name: "Tool approval" });
    gateway.script([{ calls: [{ name: echo, arguments: { text: "one" } }] }, { text: "Echoed one." }]);
    await say(page, "Echo one");
    await review.getByRole("button", { name: "More ways to allow" }).click({ timeout: 30_000 });
    await page.getByRole("menuitem", { name: "Always allow for this bot" }).click();
    await expect(page.getByText("Echoed one.")).toBeVisible({ timeout: 30_000 });
    gateway.script([{ calls: [{ name: echo, arguments: { text: "two" } }] }, { text: "Echoed two." }]);
    await say(page, "Echo two");
    await expect(page.getByText("Echoed two.")).toBeVisible({ timeout: 30_000 });
    await expect(review).toHaveCount(0);
    await idle(page);

    // The server's command changes (an extra argument): the grant no longer fits it.
    await openWorkspaceEntry(page, "Apps");
    await page.getByRole("region", { name: "Apps", exact: true }).getByRole("button", { name: "Connect an app…" }).click();
    const panel = page.getByRole("tabpanel", { name: "Connectors" });
    const row = panel.locator("li.server-item").filter({ hasText: "stdio-mcp-server" });
    await row.getByRole("button", { name: /More|actions/i }).first().click();
    await page.getByRole("menuitem", { name: "Edit details" }).click();
    const form = panel.getByRole("form", { name: /^Edit / });
    await form.getByRole("textbox", { name: "Arguments, one per line" }).fill(`${STDIO_SERVER}\n--changed`);
    await form.getByRole("button", { name: /^Save/ }).click();
    // A changed command waits switched off until the person turns it on again.
    await expect(row).toContainText("Now runs:", { timeout: 60_000 });
    await row.getByRole("switch", { name: "Turn stdio-mcp-server on" }).click();
    await expect(row).toContainText("On · 6 tools", { timeout: 60_000 });
    await page.keyboard.press("Escape");
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: echo, arguments: { text: "three" } }] }, { text: "Echoed three." }]);
    await say(page, "Echo three");
    await expect(review).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow once" }).click();
    await expect(page.getByText("Echoed three.")).toBeVisible({ timeout: 30_000 });
  });
});

test("Crew proof: a hand-off cut by closing the app reads as interrupted on reopen, with no new model call", async () => {
  test.setTimeout(180_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-proof-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    let page = launched.page;
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Research the launch market.", agent: "orin" }] } }] },
      { text: "Still researching.", delayMs: 120_000 },
    ]);
    await say(page, "Research the market");
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByRole("region", { name: "Handed to Orin" })).toContainText("Working", { timeout: 30_000 });
    await app.close();
    const calls = gateway.completions().length;

    const reopened = await relaunch(root, gateway);
    app = reopened.app;
    page = reopened.page;
    await sidebar(page).getByRole("button", { name: /^Launch team(,|$)/ }).first().click();
    const card = page.getByRole("region", { name: "Handed to Orin" });
    await expect(card).toBeVisible({ timeout: 30_000 });
    await expect(card).not.toContainText("Working");
    await expect(page.getByText("This turn was interrupted when the app restarted. Review its work before continuing.")).toBeVisible({ timeout: 30_000 });
    await page.waitForTimeout(2000);
    expect(gateway.completions().length).toBe(calls);
  } finally { await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
});

/** A small MCP server over SSE (the older transport): an event stream and a message endpoint. */
async function startSseServer() {
  const streams = new Map<string, ServerResponse>();
  const tools = [{ name: "ping", description: "Answer pong", inputSchema: { type: "object", properties: {} } }, { name: "time", description: "Tell the time", inputSchema: { type: "object", properties: {} } }];
  const server = createServer(async (request, response) => {
    const url = new URL(request.url ?? "/", "http://127.0.0.1");
    if (request.method === "GET" && url.pathname === "/sse") {
      const session = Math.random().toString(36).slice(2);
      response.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache", Connection: "keep-alive" });
      response.write(`event: endpoint\ndata: /messages?session=${session}\n\n`);
      streams.set(session, response);
      request.on("close", () => streams.delete(session));
      return;
    }
    if (request.method === "POST" && url.pathname === "/messages") {
      let body = "";
      for await (const chunk of request) body += chunk;
      response.writeHead(202).end();
      const rpc = JSON.parse(body) as { id?: number; method: string; params?: { protocolVersion?: string; name?: string } };
      if (rpc.id === undefined) return;
      const result = rpc.method === "initialize" ? { protocolVersion: rpc.params?.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "olden", version: "1" } }
        : rpc.method === "tools/list" ? { tools }
        : rpc.method === "tools/call" ? { content: [{ type: "text", text: "pong" }] } : {};
      streams.get(url.searchParams.get("session") ?? "")?.write(`event: message\ndata: ${JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result })}\n\n`);
      return;
    }
    response.writeHead(404).end();
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const port = (server.address() as { port: number }).port;
  return { url: `http://127.0.0.1:${port}/sse`, close: () => new Promise<void>((done) => { for (const stream of streams.values()) stream.end(); server.closeAllConnections(); server.close(() => done()); }) };
}

test("Crew proof: an SSE server added from the form turns on with its tools", async () => {
  test.setTimeout(120_000);
  const sse = await startSseServer();
  try {
    await withCrew(async (page) => {
      await addServer(page, JSON.stringify({ mcpServers: { olden: { type: "sse", url: sse.url } } }), "olden", "On · 2 tools");
    });
  } finally { await sse.close(); }
});
