import { _electron as electron, expect, test, type ElectronApplication, type Locator, type Page, type TestInfo } from "@playwright/test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openBotSettings } from "./crew-profile-tabs.js";
import { openWorkspaceEntry } from "./crew-helpers.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const STDIO_SERVER = resolve("tests/fixtures/stdio-mcp-server.mjs");

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  return { app, page };
}

/** Light and dark screenshots at full width and at the 780px minimum; also to PARITY_SHOTS when set. */
async function shots(app: ElectronApplication, page: Page, testInfo: TestInfo, name: string, target?: Locator) {
  const folder = process.env.PARITY_SHOTS;
  if (folder) await mkdir(folder, { recursive: true });
  for (const width of [1220, 780]) {
    await app.evaluate(({ BrowserWindow }, size) => BrowserWindow.getAllWindows()[0]!.setSize(size, 860), width);
    for (const scheme of ["light", "dark"] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await target?.scrollIntoViewIfNeeded();
      const file = `A-${name}-${scheme}${width === 780 ? "-780" : ""}.png`;
      await page.screenshot({ path: testInfo.outputPath(file) });
      if (folder) await page.screenshot({ path: join(folder, file) });
    }
  }
  await page.emulateMedia({ colorScheme: "light" });
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 860));
}

/** A local Streamable HTTP MCP server that wants `X-Api-Key: right-key-1` and offers 60 tools plus a send tool. */
async function startKeyedServer(): Promise<{ url: string; close(): Promise<void> }> {
  const body = async (request: IncomingMessage) => { let text = ""; for await (const chunk of request) text += chunk; return text; };
  const server: Server = createServer(async (request, response) => {
    if (request.headers["x-api-key"] !== "right-key-1") { response.writeHead(401, { "content-type": "application/json" }).end("{}"); return; }
    if (request.method === "DELETE") { response.writeHead(204).end(); return; }
    if (request.method !== "POST") { response.writeHead(405).end(); return; }
    const rpc = JSON.parse(await body(request)) as { id?: number; method: string; params: { protocolVersion?: string } };
    if (rpc.id === undefined) { response.writeHead(202).end(); return; }
    const result = rpc.method === "initialize" ? { protocolVersion: rpc.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "catalog", version: "1" } }
      : rpc.method === "tools/list" ? { tools: [
        ...Array.from({ length: 60 }, (_, n) => ({ name: `lookup_${n}`, description: `Look up record ${n}`, inputSchema: { type: "object" }, annotations: { readOnlyHint: true } })),
        { name: "send_message", description: "Send a message", inputSchema: { type: "object", properties: { text: { type: "string" } } } },
      ] } : { content: [{ type: "text", text: "ok" }] };
    response.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result }));
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const address = server.address() as { port: number };
  return { url: `http://127.0.0.1:${address.port}/mcp`, close: () => new Promise((done) => { server.closeAllConnections(); server.close(() => done()); }) };
}

test("Crew connectors: add a command server and a keyed URL server, fix keys, switch off, presets, always allow per bot, big servers through search", async ({}, testInfo) => {
  test.setTimeout(180_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-connectors-"));
  const gateway = await startFakeGateway([], MODELS);
  const keyed = await startKeyedServer();
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    // The starter flow opens its chats while it makes the crew; open the Workspace once it is done.
    await expect(sidebar.getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    await openWorkspaceEntry(page, "Apps");
    await page.getByRole("region", { name: "Apps", exact: true }).getByRole("button", { name: "Connect an app…" }).click();
    const panel = page.getByRole("tabpanel", { name: "Connectors" });
    await expect(panel.getByText("No custom MCP servers yet.")).toBeVisible();

    // A command server pasted as a command line: tested, then on with its tool count.
    await panel.getByRole("button", { name: "Add custom connector" }).click();
    const form = panel.getByRole("form", { name: "Add an MCP server" });
    await form.getByRole("textbox", { name: /Paste the server's link/ }).fill(`node ${STDIO_SERVER}`);
    await expect(form.getByRole("status")).toHaveText(/^Ready to add stdio-mcp-server \(node /);
    await form.getByRole("button", { name: "Edit details" }).click();
    await expect(form.getByRole("textbox", { name: "Command", exact: true })).toHaveValue("node");
    await shots(app, page, testInfo, "connectors-add-form", form);
    await form.getByRole("button", { name: "Add", exact: true }).click();
    const servers = panel.getByRole("list", { name: "Your MCP servers" });
    const stdioRow = servers.getByRole("listitem").filter({ hasText: "stdio-mcp-server" });
    await expect(stdioRow).toContainText("On · 6 tools", { timeout: 60_000 });

    // A URL server with the wrong key is saved but off; Fix the keys turns it on.
    await panel.getByRole("button", { name: "Add custom connector" }).click();
    await form.getByRole("textbox", { name: /Paste the server's link/ }).fill(JSON.stringify({ mcpServers: { catalog: { url: keyed.url, headers: { "X-Api-Key": "wrong-key-1" } } } }));
    await form.getByRole("button", { name: "Add", exact: true }).click();
    const keyedRow = servers.getByRole("listitem").filter({ hasText: "catalog" });
    await expect(keyedRow).toContainText("Saved, but off: the test failed.");
    await expect(keyedRow).toContainText("didn't accept the keys (HTTP 401)");
    await keyedRow.getByRole("button", { name: "Fix the keys" }).click();
    const fix = keyedRow.getByRole("form", { name: "Fix the keys for catalog" });
    await shots(app, page, testInfo, "connectors-fix-keys", fix);
    await fix.getByLabel("X-Api-Key").fill("right-key-1");
    await fix.getByRole("button", { name: "Save and test" }).click();
    await expect(keyedRow).toContainText("On · 61 tools");
    await expect(keyedRow).toContainText("On · 61 tools · found through tool search");

    // Switch off and on again.
    await keyedRow.getByRole("switch", { name: "Turn catalog off" }).click();
    await expect(keyedRow).toContainText("catalog is now off");
    await expect(keyedRow.getByText("Off", { exact: true })).toBeVisible();
    await keyedRow.getByRole("switch", { name: "Turn catalog on" }).click();
    // No bot uses it yet: turning it on asks which bots get it, the first one ticked.
    await keyedRow.getByRole("group", { name: "Which bots can use catalog?" }).getByRole("button", { name: "Turn on" }).click();
    await expect(keyedRow).toContainText("On · 61 tools");

    // A preset opens the form with the command and empty rows for the account.
    await panel.getByRole("button", { name: "Set up Email (IMAP and SMTP)" }).click();
    const preset = panel.getByRole("form", { name: "Add Email (IMAP and SMTP)" });
    await expect(preset.getByRole("textbox", { name: "Arguments, one per line" })).toHaveValue("-y\nimap-mcp");
    await expect(preset.getByRole("textbox", { name: "Variable name" })).toHaveCount(4);
    await shots(app, page, testInfo, "connectors-preset", preset);
    await preset.getByRole("button", { name: "Cancel" }).click();
    await shots(app, page, testInfo, "connectors-servers", servers);
    await page.keyboard.press("Escape");

    // Nova may use both servers; its run lists the command server's tools and reaches the big one through search.
    const statuses = await page.evaluate(() => window.desktop.connectors());
    const stdioId = statuses.find((row) => row.name === "stdio-mcp-server")!.id;
    await page.evaluate(async () => {
      const roster = await window.desktop.crew.roster();
      const nova = roster.bots.find((bot) => bot.name === "Nova")!;
      const ids = (await window.desktop.connectors()).filter((row) => row.custom && row.connectionId).map((row) => row.id);
      await window.desktop.crew.setConnectors(nova.id, ids);
    });
    const echo = `mcp__${stdioId.replace("-", "_")}__echo`;
    gateway.script([{ calls: [{ name: echo, arguments: { text: "hello" } }] }, { text: "Echoed once." }]);
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Echo hello");
    await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible({ timeout: 30_000 });
    await shots(app, page, testInfo, "connectors-always-allow", review);
    await review.getByRole("button", { name: "More ways to allow" }).click();
    await page.getByRole("menuitem", { name: "Always allow for this bot" }).click();
    await expect(page.getByText("Echoed once.")).toBeVisible({ timeout: 30_000 });
    const listed = ((gateway.completions().at(-1)!.tools ?? []) as { function?: { name?: string } }[]).map((tool) => tool.function?.name ?? "");
    expect(listed).toContain(echo);
    expect(listed).toEqual(expect.arrayContaining(["search_tools", "describe_tool", "call_tool"]));
    expect(listed.some((name) => name.endsWith("__send_message"))).toBe(true);
    expect(listed.some((name) => name.endsWith("__lookup_7"))).toBe(false);

    // The next call runs without asking; the grant shows in Nova's profile with Remove.
    gateway.script([{ calls: [{ name: echo, arguments: { text: "again" } }] }, { text: "Echoed twice." }]);
    await input.fill("Echo again");
    await input.press("Enter");
    await expect(page.getByText("Echoed twice.")).toBeVisible({ timeout: 30_000 });
    await expect(review).toHaveCount(0);
    // The grant lists in the bot's settings, under its connectors.
    await openBotSettings(page, "Connectors");
    const grants = page.getByRole("list", { name: "Always allowed tools" });
    await expect(grants).toContainText("stdio-mcp-server");
    await grants.getByRole("button", { name: /Stop always allowing/ }).click();
    await expect(grants).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await keyed.close(); if (!process.env.KEEP_ROOT) await rm(root, { recursive: true, force: true }); else console.log("root", root);
  }
});
