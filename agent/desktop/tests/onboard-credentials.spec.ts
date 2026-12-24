import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { startServer, type FakeServer } from "../src/main/connector-fake-server.js";
import { starterCrew } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";
import { allText, answerDialogs, launchSetup, put, SECRETS } from "./setup-helpers.js";

/** Setting up credentials after onboarding, as a first-time person does it: every fix is reached by clicks from where the person is. */
const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const KEY = "good-key-0042";

/** A Streamable HTTP MCP server that answers only `Authorization: Bearer good-key-0042`. */
async function keyedServer(): Promise<{ url: string; close(): Promise<void> }> {
  const body = async (request: IncomingMessage) => { let text = ""; for await (const chunk of request) text += chunk; return text; };
  const server: Server = createServer(async (request, response) => {
    if (request.headers.authorization !== `Bearer ${KEY}`) { response.writeHead(401, { "content-type": "application/json" }).end("{}"); return; }
    if (request.method === "DELETE") { response.writeHead(204).end(); return; }
    const rpc = JSON.parse(await body(request)) as { id?: number; method: string; params: { protocolVersion?: string } };
    if (rpc.id === undefined) { response.writeHead(202).end(); return; }
    const result = rpc.method === "initialize" ? { protocolVersion: rpc.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "docs", version: "1" } }
      : rpc.method === "tools/list" ? { tools: [{ name: "search_docs", description: "Search docs", inputSchema: { type: "object" }, annotations: { readOnlyHint: true } }] }
      : { content: [{ type: "text", text: "found" }] };
    response.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result }));
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  return { url: `http://127.0.0.1:${(server.address() as { port: number }).port}/mcp`, close: () => new Promise((done) => { server.closeAllConnections(); server.close(() => done()); }) };
}

/** Claude Code's settings with a URL server holding a key header and a command server holding a key variable. */
async function claudeHome(root: string, docsUrl: string): Promise<void> {
  await put(join(root, ".claude", "agents", "reviewer.md"), "---\nname: reviewer\ndescription: Reviews pull requests\n---\n\nYou review code.\n");
  await put(join(root, ".claude.json"), JSON.stringify({ mcpServers: {
    docs: { type: "http", url: docsUrl, headers: { Authorization: SECRETS[0] } },
    tracker: { type: "stdio", command: "node", args: [resolve("tests/fixtures/stdio-mcp-server.mjs")], env: { TRACKER_KEY: SECRETS[2], FIXTURE_REQUIRE: "TRACKER_KEY" } },
  } }));
}

/** The person's browser on a sign-in page: approves, declines, or never comes back. */
async function browser(app: ElectronApplication, mode: "approve" | "decline" | "away"): Promise<void> {
  await app.evaluate(({ shell }, how) => {
    shell.openExternal = async (url: string) => {
      const target = new URL(url);
      const redirect = target.searchParams.get("redirect_uri"); const state = target.searchParams.get("state");
      if (!redirect || how === "away") return;
      if (how === "decline") { await fetch(`${redirect}?error=access_denied&state=${state}`); return; }
      const { code } = await (await fetch(url)).json() as { code: string };
      await fetch(`${redirect}?code=${code}&state=${state}`);
    };
  }, mode);
}

/** Settings > Connectors, opened the way the app menu opens Settings. */
async function connectorSettings(app: ElectronApplication, page: Page) {
  const sheet = page.getByRole("dialog", { name: "Settings", exact: true });
  await expect(async () => {
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await expect(sheet).toBeVisible({ timeout: 1_000 });
  }).toPass({ timeout: 15_000 });
  await sheet.getByRole("tab", { name: "Connectors", exact: true }).click();
  return page.getByRole("tabpanel", { name: "Connectors" });
}

/** A Crew with the starter bots, its Notion pointed at a fake server with its own sign-in. */
async function crewWithNotion(root: string, gateway: FakeGateway, fake: FakeServer, extra: Record<string, string> = {}) {
  const launched = await launchSetup(root, gateway, "crew", { EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TEST_DIRECTORY: JSON.stringify({ notion: `${fake.base}/mcp` }), ...extra });
  await expect(launched.page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await starterCrew(launched.page);
  await launched.page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
  return launched;
}
/** Sends a message; callers wait for the previous reply first (a message sent while a bot works steers that reply). */
async function send(page: Page, text: string) {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}
const toolNames = (gateway: FakeGateway) => ((gateway.completions().at(-1)!.tools ?? []) as { function?: { name?: string } }[]).map((tool) => tool.function?.name ?? "");

for (const variant of ["crew", "classic"] as const) {
  test(`Credentials (${variant}): an imported server's missing keys are typed into its own row on Brought in, never shown back or saved in the clear`, async () => {
    test.setTimeout(150_000);
    const root = await mkdtemp(join(tmpdir(), `exp-onboard-cred-import-${variant}-`));
    const gateway = await startFakeGateway([], MODELS);
    const docs = await keyedServer();
    let app: ElectronApplication | undefined;
    try {
      await claudeHome(root, docs.url);
      let page: Page;
      ({ app, page } = await launchSetup(root, gateway, variant));
      await page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: /Claude Code/ }).click();
      await page.getByRole("dialog", { name: "Review what comes in" }).getByRole("button", { name: "Import" }).click();
      const done = page.getByRole("dialog", { name: "Brought in" });
      const docsRow = done.locator('.setup-connect-row', { hasText: "docs" });
      // Each row says what is missing; Connect asks for exactly that, right here.
      await expect(docsRow.getByRole("status")).toHaveText("Needs a key");
      await docsRow.getByRole("button", { name: "Connect docs" }).click();
      await expect(page.getByRole("dialog", { name: "Settings", exact: true })).toHaveCount(0);
      // Only the key: the Bearer scheme the header needs is added for the person.
      const field = docsRow.getByLabel("Authorization");
      await expect(field).toHaveAttribute("type", "password");
      await field.fill(KEY);
      await docsRow.getByRole("button", { name: "Save and test" }).click();
      await expect(docsRow.getByRole("status")).toHaveText("Connected", { timeout: 30_000 });
      // The command server asks for its variables the same way.
      const trackerRow = done.locator('.setup-connect-row', { hasText: "tracker" });
      await trackerRow.getByRole("button", { name: "Connect tracker" }).click();
      await trackerRow.getByLabel("TRACKER_KEY").fill("tracker-secret-77");
      await trackerRow.getByLabel("FIXTURE_REQUIRE").fill("TRACKER_KEY");
      await trackerRow.getByRole("button", { name: "Save and test" }).click();
      await expect(trackerRow.getByRole("status")).toHaveText("Connected", { timeout: 60_000 });
      const statuses = await page.evaluate(() => window.desktop.connectors());
      expect(statuses.find((row) => row.name === "docs")).toMatchObject({ enabled: true, toolCount: 1 });
      expect(statuses.find((row) => row.name === "docs")?.missingKeys).toBeUndefined();
      // Never shown back, never on disk in the clear.
      expect(await page.content()).not.toContain(KEY);
      expect(await page.content()).not.toContain("tracker-secret-77");
      const files = await allText(join(root, "app")) + await allText(join(root, "config"));
      for (const secret of [KEY, "tracker-secret-77", ...SECRETS]) expect(files).not.toContain(secret);
      if (variant === "crew") {
        await done.getByRole("button", { name: "Continue" }).click();
        await page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("textbox", { name: "What should your bots call you?" }).fill("Sam");
        await page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Continue" }).click();
        await page.getByRole("dialog", { name: "Stay in the loop" }).getByRole("button", { name: "Start chatting" }).click();
        const file = join(root, "Documents", "everything.crew.md");
        await put(file, "");
        await answerDialogs(app, { save: file });
        const sheet = page.getByRole("dialog", { name: "Settings", exact: true });
        await connectorSettings(app, page);
        await sheet.getByRole("tab", { name: "Import and export" }).click();
        await sheet.locator('[data-action="setup-export"]').click();
        await expect(sheet.getByText(`Saved to ${file}`)).toBeVisible();
        const text = await readFile(file, "utf8");
        for (const secret of [KEY, "tracker-secret-77", ...SECRETS]) expect(text).not.toContain(secret);
      }
    } finally {
      await app?.close(); await gateway.close(); await docs.close(); await rm(root, { recursive: true, force: true });
    }
  });
}

test("Credentials: a server that came in without its key says so in Settings, with Add the key in its row", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-onboard-cred-later-"));
  const gateway = await startFakeGateway([], MODELS);
  const docs = await keyedServer();
  let app: ElectronApplication | undefined;
  try {
    await claudeHome(root, docs.url);
    let page: Page;
    ({ app, page } = await launchSetup(root, gateway, "crew"));
    await page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: /Claude Code/ }).click();
    await page.getByRole("dialog", { name: "Review what comes in" }).getByRole("button", { name: "Import" }).click();
    await page.getByRole("dialog", { name: "Brought in" }).getByRole("button", { name: "Continue" }).click();
    await page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Continue" }).click();
    await page.getByRole("dialog", { name: "Stay in the loop" }).getByRole("button", { name: "Start chatting" }).click();
    const panel = await connectorSettings(app, page);
    const row = panel.getByRole("list", { name: "Your MCP servers" }).getByRole("listitem").filter({ hasText: "docs" });
    await expect(row).toContainText("Needs Authorization to start.");
    await row.getByRole("button", { name: "Add the key" }).click();
    await row.getByRole("form", { name: "Fix the keys for docs" }).getByLabel("Authorization").fill(KEY);
    await row.getByRole("button", { name: "Save and test" }).click();
    await expect(row).toContainText("On · 1 tool", { timeout: 30_000 });
    await expect(row).not.toContainText("Needs Authorization");
  } finally {
    await app?.close(); await gateway.close(); await docs.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Credentials: a directory sign-in that is declined says why in one line, and Connect again finishes it", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-onboard-cred-oauth-"));
  const gateway = await startFakeGateway([], MODELS);
  const fake = await startServer(true);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await crewWithNotion(root, gateway, fake));
    const panel = await connectorSettings(app, page);
    await panel.getByRole("searchbox", { name: "Search connectors" }).fill("notion");
    // The person closes the browser: waiting shows, Cancel ends it with nothing to read.
    await browser(app, "away");
    await panel.getByRole("button", { name: "Connect Notion" }).click();
    const card = panel.locator('[data-connector="notion"]');
    await expect(card).toContainText("Finish signing in in your browser.");
    await card.getByRole("button", { name: "Cancel" }).click();
    await expect(card.getByRole("button", { name: "Connect Notion" })).toBeVisible();
    await expect(card.getByRole("alert")).toHaveCount(0);
    // Declined in the browser: one line says so; Connect is right there.
    await browser(app, "decline");
    await card.getByRole("button", { name: "Connect Notion" }).click();
    await expect(card.getByRole("alert")).toHaveText("Notion didn't connect because the sign-in was declined.", { timeout: 30_000 });
    await browser(app, "approve");
    await card.getByRole("button", { name: "Connect Notion" }).click();
    await expect(panel.locator('[data-connector="notion"]').getByRole("button", { name: "Manage Notion" })).toBeVisible({ timeout: 30_000 });
    await expect(panel.locator('[data-connector="notion"]').getByRole("alert")).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await fake.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Credentials: a sign-in that ended mid-chat is named above the chat with Reconnect, and the bot has the app again", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-onboard-cred-expired-"));
  const gateway = await startFakeGateway([], MODELS);
  const fake = await startServer(true);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await crewWithNotion(root, gateway, fake));
    await browser(app, "approve");
    // Nova asks for Notion; one Connect signs in and gives Nova access, then Continue.
    gateway.script([{ calls: [{ name: "request_connector", arguments: { app: "Notion", reason: "I need Notion to read the plan." } }] }, { text: "Connect it and I will go on." }, { text: "Read it." }]);
    await send(page, "Read the launch plan in Notion");
    const card = page.getByRole("region", { name: "Connect Notion" });
    await card.getByRole("button", { name: "Connect Notion" }).click({ timeout: 30_000 });
    await card.getByRole("button", { name: "Continue" }).click({ timeout: 30_000 });
    await expect(page.getByText("Read it.")).toBeVisible({ timeout: 30_000 });
    expect(toolNames(gateway)).toContain("mcp__notion__search_issues");

    // Notion revokes the app: the next message goes on without it, and says so with Reconnect.
    fake.accepted.clear(); fake.refuseRefresh = true;
    gateway.script([{ text: "Notion is not connected right now." }]);
    await send(page, "Find the launch page");
    const line = page.getByRole("region", { name: "Check Notion" });
    await expect(line).toContainText("Notion is signed out, so this message went on without it.", { timeout: 30_000 });
    await expect(page.getByText("Notion is not connected right now.")).toBeVisible({ timeout: 30_000 });
    // The bot is told, so it can say what is missing instead of failing on a tool it does not have.
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("Notion is not connected right now (its sign-in ended)");
    // Nova's settings keep Notion in its list, with Reconnect, instead of dropping it.
    await openBotSettings(page, "Connectors");
    const needs = page.locator("aside.crew-settings [data-needs='notion']");
    await expect(needs).toContainText("Needs a sign-in");
    await expect(needs.getByRole("button", { name: "Reconnect Notion" })).toBeVisible();
    for (let step = 0; step < 3 && await page.locator("aside.crew-settings").count(); step++) await page.locator("aside.crew-settings").locator(".crew-settings-back, .crew-settings-page-back").first().click();
    // A later message still says so (the account stays signed out until reconnected).
    await line.getByRole("button", { name: "Dismiss" }).click();
    gateway.script([{ text: "Still without Notion." }]);
    await send(page, "Try again");
    await expect(line).toContainText("Notion is signed out", { timeout: 30_000 });
    await expect(page.getByText("Still without Notion.")).toBeVisible({ timeout: 30_000 });

    fake.refuseRefresh = false;
    await line.getByRole("button", { name: "Reconnect Notion" }).click();
    await expect(line).toContainText("Notion is connected again.", { timeout: 30_000 });
    gateway.script([{ text: "Found it." }]);
    await send(page, "Find the launch page");
    await expect(page.getByText("Found it.")).toBeVisible({ timeout: 30_000 });
    expect(toolNames(gateway)).toContain("mcp__notion__search_issues");
  } finally {
    await app?.close(); await gateway.close(); await fake.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Credentials: a bot's suggestion card and the Connect line under a reply sign in where they are and give that bot the app", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-onboard-cred-inchat-"));
  const gateway = await startFakeGateway([], MODELS);
  const fake = await startServer(true);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await crewWithNotion(root, gateway, fake, { EXP_CODE_DESKTOP_DISCOVERY: "on" }));
    await browser(app, "approve");
    // Talk that names an app: the line under the reply connects it in one click.
    gateway.script([{ text: "I can do that once Notion is connected." }]);
    await send(page, "Can you read my Notion pages?");
    const connectLine = page.locator("[data-line='connect']");
    await connectLine.getByRole("button", { name: "Connect Notion" }).click({ timeout: 30_000 });
    await expect(connectLine.getByRole("status")).toHaveText("Connected. Nova can use it.", { timeout: 30_000 });
    await expect(page.getByRole("dialog", { name: "Settings", exact: true })).toHaveCount(0);
    gateway.script([{ text: "Ready." }]);
    await send(page, "Now?");
    await expect(page.getByText("Ready.")).toBeVisible({ timeout: 30_000 });
    expect(toolNames(gateway)).toContain("mcp__notion__search_issues");

    // A bot's suggestion for an app already connected but not given to Orin: Connect gives it to Orin.
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Orin", exact: true }).click();
    gateway.script([{ calls: [{ name: "suggest_connector", arguments: { connector: "notion", why: "Notion would let me read the plan myself." } }] }, { text: "Meanwhile, a draft." }]);
    await send(page, "Plan the launch");
    const suggestion = page.getByRole("region", { name: /Notion/ }).last();
    await suggestion.getByRole("button", { name: "Connect" }).click({ timeout: 30_000 });
    await expect(suggestion.getByRole("status")).toHaveText("Connected. Orin can use it.", { timeout: 30_000 });
    const orin = await page.evaluate(async () => {
      const roster = await window.desktop.crew.roster();
      const bot = roster.bots.find((entry) => entry.name === "Orin")!;
      return (await window.desktop.state()).conversations.find((entry) => entry.id === bot.conversationId)?.connectors?.map((entry) => entry.id) ?? [];
    });
    expect(orin).toContain("notion");
  } finally {
    await app?.close(); await gateway.close(); await fake.close(); await rm(root, { recursive: true, force: true });
  }
});
