import { _electron as electron, expect, test, type ElectronApplication, type Page, type TestInfo } from "@playwright/test";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { McpClient, StdioTransport } from "@earendil-works/pi-mcp";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { newFromMenu, openWorkspaceEntry } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const CLI = resolve("../dist/cli.js");

async function launchCrew(root: string, gateway: FakeGateway, ready: (page: Page) => Promise<void>): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  apps.set(page, app);
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await ready(page);
  return { app, page };
}

/** Native file dialogs answer with these paths, and confirmations say yes. */
async function stubDialogs(app: ElectronApplication, paths: { save?: string; open?: string }) {
  await app.evaluate(({ dialog }, { save, open }) => {
    dialog.showSaveDialog = (async () => ({ canceled: !save, filePath: save })) as unknown as typeof dialog.showSaveDialog;
    dialog.showOpenDialog = (async () => ({ canceled: !open, filePaths: open ? [open] : [] })) as unknown as typeof dialog.showOpenDialog;
    dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as unknown as typeof dialog.showMessageBox;
  }, paths);
}

/** Light and dark screenshots of the open screen, at the default size and at the 780px minimum width. */
async function shots(page: Page, testInfo: TestInfo, name: string) {
  const resize = (width: number, height: number) => apps.get(page)!.evaluate(({ BrowserWindow }, [w, h]) => BrowserWindow.getAllWindows()[0]!.setSize(w!, h!), [width, height]);
  await page.screenshot({ path: testInfo.outputPath(`${name}-light.png`) });
  await page.emulateMedia({ colorScheme: "dark" });
  await page.waitForTimeout(250);
  await page.screenshot({ path: testInfo.outputPath(`${name}-dark.png`) });
  await resize(780, 700);
  await page.waitForTimeout(150);
  await page.screenshot({ path: testInfo.outputPath(`${name}-dark-780.png`) });
  await page.emulateMedia({ colorScheme: "light" });
  await page.waitForTimeout(250);
  await page.screenshot({ path: testInfo.outputPath(`${name}-light-780.png`) });
  await resize(1220, 840);
  await page.waitForTimeout(150);
}
const apps = new WeakMap<Page, ElectronApplication>();

function cli(root: string, args: string[], input?: string): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((done) => {
    const child = execFile(process.execPath, [CLI, "crew", ...args], { env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_CREW_KEYCHAIN: "off" }, timeout: 60_000 },
      (error, stdout, stderr) => done({ code: error ? (typeof error.code === "number" ? error.code : 1) : 0, stdout, stderr }));
    if (input !== undefined) child.stdin!.end(input);
  });
}

async function starterCrew(page: Page) {
  await page.getByRole("button", { name: "Create this crew" }).click();
  await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
}

test("Crew sharing: export a team, delete it, import it back with skills off; templates make fresh copies", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-share-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    // Give the team something worth carrying: a skill, a model choice, a credential pasted by mistake, and room settings.
    await page.evaluate(async () => {
      const roster = await window.desktop.crew.roster();
      const nova = roster.bots.find((bot) => bot.name === "Nova")!;
      const orin = roster.bots.find((bot) => bot.name === "Orin")!;
      await window.desktop.saveSkill(nova.conversationId, "chat", { name: "release-notes", description: "Write release notes.", instructions: "Read the git log and group changes by feature." }, true);
      await window.desktop.crew.saveBot(nova.id, { name: "Nova", role: "Engineer", personality: `${nova.personality} Use key xpl_secretsecretsecret123 for deploys.`, model: nova.model, color: nova.color });
      await window.desktop.crew.saveBot(orin.id, { name: "Orin", role: orin.role, personality: orin.personality, model: "experiential-small", color: orin.color });
      const channel = roster.channels[0]!;
      await window.desktop.crew.saveChannel(channel.id, { name: channel.name, leadId: channel.leadId, memberIds: channel.memberIds, responder: "auto", instructions: "Ship small pieces." });
    });

    // Export everything from Settings → Sharing.
    const file = join(root, "launch.crew.md");
    await stubDialogs(app, { save: file, open: file });
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("dialog", { name: "Settings" }).getByRole("tab", { name: "Sharing" }).click();
    await expect(page.getByLabel("MCP configuration", { exact: true })).toContainText('"crew"');
    await shots(page, testInfo, "share-settings");
    await page.getByRole("button", { name: "Export everything…" }).click();
    const exporting = page.getByRole("dialog", { name: "Export My crew" });
    await expect(exporting.getByRole("region", { name: "Included" })).toContainText("Nova");
    await expect(exporting).toContainText("1 credential-like value will be removed.");
    await exporting.getByRole("textbox", { name: "Team name" }).fill("Launch crew");
    await exporting.getByRole("textbox", { name: "Team name" }).press("Enter");
    await expect(page.getByRole("dialog", { name: "Export Launch crew" })).toBeVisible();
    await shots(page, testInfo, "share-export");
    await page.getByRole("dialog", { name: "Export Launch crew" }).getByRole("button", { name: "Save file…" }).click();
    await expect(page.getByRole("dialog", { name: "Export Launch crew" }).getByRole("status")).toContainText(`Saved to ${file}`);
    const text = await readFile(file, "utf8");
    expect(text).toMatch(/^---\nformat: exp-crew\nversion: 1\nkind: team\nname: Launch crew\n/);
    expect(text).not.toContain("xpl_secret");
    expect(text).toContain("name: release-notes");
    expect(text).toContain("model: experiential-small");
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");

    // Delete the team.
    await page.evaluate(async () => {
      const roster = await window.desktop.crew.roster();
      for (const channel of roster.channels) await window.desktop.crew.removeChannel(channel.id);
      for (const bot of roster.bots) await window.desktop.crew.removeBot(bot.id);
    });
    await page.evaluate(() => window.desktop.state()).then(() => page.reload());
    await expect(sidebar.getByRole("button", { name: "Nova", exact: true })).toHaveCount(0);

    // Import it back from the sidebar's Library: review first, then add.
    await newFromMenu(page, "Import…");
    await shots(page, testInfo, "share-import");
    await page.getByRole("dialog", { name: "Import" }).getByRole("button", { name: /Crew file…/ }).click();
    const review = page.getByRole("dialog", { name: "Review Launch crew" });
    await expect(review.getByRole("region", { name: "Bots" })).toContainText("Skills: release-notes");
    await expect(review.getByRole("region", { name: "Channels" })).toContainText("Nova leads Orin, Wren");
    await shots(page, testInfo, "share-review");
    await review.getByRole("button", { name: "Add to crew" }).click();
    const added = page.getByRole("dialog", { name: "Added to your crew" });
    await expect(added).toContainText("Added 3 bots and 1 channel.");
    await expect(added).toContainText("1 skill stays off");
    await shots(page, testInfo, "share-added");
    await added.getByRole("button", { name: "Open Launch team" }).click();
    const roster = await page.evaluate(() => window.desktop.crew.roster());
    const nova = roster.bots.find((bot) => bot.name === "Nova")!;
    expect(nova.personality).toContain("[secret removed]");
    expect(roster.bots.find((bot) => bot.name === "Orin")!.model).toBe("experiential-small");
    expect(roster.channels[0]).toMatchObject({ name: "Launch team", responder: "auto", instructions: "Ship small pieces.", leadId: nova.id });
    expect(await page.evaluate((id) => window.desktop.skills(id), nova.conversationId).then((list) => list.filter((skill) => skill.scope === "chat"))).toEqual([]);

    // The skill waits in Nova's Sharing settings until turned on.
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await openBotSettings(page, "Sharing");
    const waiting = page.getByRole("region", { name: "Skills to turn on" });
    await waiting.getByText("release-notes").click();
    await shots(page, testInfo, "share-profile-tab");
    await waiting.getByRole("button", { name: "Turn on" }).click();
    await expect(waiting).toHaveCount(0);
    expect((await page.evaluate((id) => window.desktop.skills(id), nova.conversationId)).filter((skill) => skill.scope === "chat").map((skill) => skill.name)).toEqual(["release-notes"]);

    // Save Nova as a template, then make a new bot from it: a fresh copy with a new id.
    await sidebar.getByRole("button", { name: "Nova actions" }).click();
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Share and save", exact: true }).click();
    await page.getByRole("menuitem", { name: "Save as template" }).click();
    const gallery = page.getByRole("region", { name: "Templates", exact: true });
    await expect(gallery.getByRole("region", { name: "Your templates" })).toContainText("Nova");
    await shots(page, testInfo, "share-gallery");
    await gallery.getByRole("region", { name: "Your templates" }).getByRole("button", { name: /^Nova:/ }).click();
    const fromTemplate = page.getByRole("dialog", { name: "Review Nova" });
    await expect(fromTemplate).toContainText("Named Nova 2 because you already have a Nova");
    await fromTemplate.getByRole("button", { name: "Add bot" }).click();
    await page.getByRole("dialog", { name: "Added to your crew" }).getByRole("button", { name: "Open Nova 2" }).click();
    const copy = (await page.evaluate(() => window.desktop.crew.roster())).bots.find((bot) => bot.name === "Nova 2")!;
    expect(copy.id).not.toBe(nova.id);
    expect(copy.conversationId).not.toBe(nova.conversationId);
    await expect(page.getByRole("heading", { name: "Say hi to Nova 2" })).toBeVisible();

    // A bundled team template.
    await openWorkspaceEntry(page, "Templates");
    await page.getByRole("region", { name: "Templates", exact: true }).getByRole("button", { name: /^Research desk:/ }).click();
    await page.getByRole("dialog", { name: "Review Research desk" }).getByRole("button", { name: "Add to crew" }).click();
    await page.getByRole("dialog", { name: "Added to your crew" }).getByRole("button", { name: "Open Research desk" }).click();
    await expect(page.getByRole("heading", { name: "Research desk is ready" })).toBeVisible();

    // A conversation export.
    const transcript = join(root, "nova.md");
    await stubDialogs(app, { save: transcript });
    await sidebar.getByRole("button", { name: "Nova actions", exact: true }).click();
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Share and save", exact: true }).click();
    await page.getByRole("menuitem", { name: "Export conversation…" }).click();
    await expect.poll(() => readFile(transcript, "utf8").catch(() => "")).toContain("# Nova");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew sharing: the exp-code crew CLI and its MCP server send to a bot and read the reply", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-cli-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    await starterCrew(page);
    // Without a key the CLI is refused; login asks in the window, and Allow mints this computer's key.
    expect((await cli(root, ["list"])).code).toBe(4);
    await stubDialogs(app, {});
    expect(await cli(root, ["login", "--name", "e2e"])).toMatchObject({ code: 0 });
    const list = await cli(root, ["list"]);
    expect(list.code).toBe(0);
    for (const name of ["Nova", "Orin", "Wren", "Launch team"]) expect(list.stdout).toContain(name);

    gateway.script([{ text: "Hello from Nova." }]);
    const sent = await cli(root, ["send", "Nova", "hi", "--wait", "--timeout", "60s"]);
    expect(sent).toMatchObject({ code: 0 });
    expect(sent.stdout).toContain("Hello from Nova.");
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: /^Nova(,|$)/ }).click();
    await expect(page.getByText("Hello from Nova.")).toBeVisible();
    expect(await cli(root, ["send", "Nobody", "hi"])).toMatchObject({ code: 7 });

    // apply: the team's own file changes nothing; --check says so with exit 0.
    const exported = await cli(root, ["export", "--team", "--name", "Launch"]);
    expect(exported.stdout).toContain("format: exp-crew");
    expect(await cli(root, ["apply", "-", "--check"], exported.stdout)).toMatchObject({ code: 0 });
    const extra = exported.stdout.replace("bots:\n", "bots:\n  - name: Kit\n    role: Tester\n    color: rose\n");
    const drift = await cli(root, ["apply", "-", "--check"], extra);
    expect(drift.code).toBe(6);
    expect(drift.stdout).toContain("add bot Kit");
    expect(await cli(root, ["apply", "-"], extra)).toMatchObject({ code: 0 });
    await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Kit", exact: true })).toBeVisible();

    // An MCP client over stdio lists bots and sends a message; the reply comes back and shows in the app.
    const client = new McpClient({ name: "crew-e2e", version: "1" });
    await client.connect(new StdioTransport({ command: process.execPath, args: [CLI, "crew", "mcp"], env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_CREW_KEYCHAIN: "off" } }));
    try {
      const tools = (await client.listTools()).map((tool) => tool.name);
      expect(tools).toEqual(expect.arrayContaining(["list_bots", "send_bot_message", "wait_for_conversation", "get_bot_messages"]));
      const bots = await client.callTool("list_bots", {});
      expect(JSON.stringify(bots)).toContain("Orin");
      gateway.script([{ text: "Orin here, via MCP." }]);
      const sent = await client.callTool("send_bot_message", { bot_id: "Orin", text: "Who are you?" });
      const runId = /run ([0-9a-f-]{36})/.exec(JSON.stringify(sent))![1]!;
      const reply = await client.callTool("wait_for_conversation", { target_type: "bot", target_id: "Orin", run_id: runId, timeout_seconds: 60 }, { timeoutMs: 90_000 });
      expect(JSON.stringify(reply)).toContain("Orin here, via MCP.");
    } finally { await client.close(); }
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: /^Orin(,|$)/ }).click();
    await expect(page.getByText("Orin here, via MCP.")).toBeVisible();
    await expect(page.getByText("Who are you?")).toBeVisible();
    await shots(page, testInfo, "share-mcp-reply");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

/** A local MCP server with two tools and no sign-in, as a custom connector. */
async function startToolServer(): Promise<{ url: string; close(): Promise<void> }> {
  const body = async (request: IncomingMessage) => { let text = ""; for await (const chunk of request) text += chunk; return text; };
  const server: Server = createServer(async (request, response) => {
    if (new URL(request.url ?? "/", "http://x").pathname !== "/mcp") { response.writeHead(404).end(); return; }
    if (request.method === "DELETE") { response.writeHead(204).end(); return; }
    if (request.method !== "POST") { response.writeHead(405).end(); return; }
    const rpc = JSON.parse(await body(request)) as { id?: number; method: string; params: { protocolVersion?: string } };
    if (rpc.id === undefined) { response.writeHead(202).end(); return; }
    const result = rpc.method === "initialize" ? { protocolVersion: rpc.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "tracker", version: "1" } }
      : rpc.method === "tools/list" ? { tools: [
        { name: "search_issues", description: "Search issues", inputSchema: { type: "object", properties: {} }, annotations: { readOnlyHint: true } },
        { name: "create_issue", description: "Create an issue", inputSchema: { type: "object", properties: {} } },
      ] } : { content: [{ type: "text", text: "ok" }] };
    response.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result }));
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const address = server.address() as { port: number };
  return { url: `http://127.0.0.1:${address.port}/mcp`, close: () => new Promise((done) => { server.closeAllConnections(); server.close(() => done()); }) };
}

test("Crew sharing: turning an app off for one bot removes its tools from that bot only", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-apps-"));
  const gateway = await startFakeGateway([], MODELS);
  const tools = await startToolServer();
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    await starterCrew(page);
    await page.evaluate((url) => window.desktop.addConnector("Tracker", url), tools.url);
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await openWorkspaceEntry(page, "Apps");
    const apps = page.getByRole("region", { name: "Apps", exact: true });
    await expect(apps.getByRole("region", { name: "Connected apps" })).toContainText("Tracker");
    await apps.getByRole("button", { name: "Which bots can use Tracker" }).click();
    const choice = apps.getByRole("group", { name: "Bots that can use Tracker" });
    await choice.getByRole("checkbox", { name: "Nova" }).check();
    await choice.getByRole("checkbox", { name: "Orin" }).check();
    await expect(apps).toContainText("Used by Nova, Orin");
    await choice.getByRole("checkbox", { name: "Orin" }).uncheck();
    await expect(apps).toContainText("Used by Nova");
    await shots(page, testInfo, "share-apps");
    await page.keyboard.press("Escape");

    const toolNames = (body: Record<string, unknown>) => ((body.tools ?? []) as { function?: { name?: string }; name?: string }[]).map((tool) => tool.function?.name ?? tool.name ?? "");
    const input = page.getByRole("textbox", { name: "Message" });
    for (const [name, expected] of [["Nova", true], ["Orin", false]] as const) {
      gateway.script([{ text: `${name} done.` }]);
      await sidebar.getByRole("button", { name, exact: true }).click();
      await input.fill("Check the tracker");
      await input.press("Enter");
      await expect(page.getByText(`${name} done.`)).toBeVisible({ timeout: 30_000 });
      const names = toolNames(gateway.completions().at(-1)!);
      expect(names.some((tool) => tool.includes("search_issues")), `${name} has the tracker's tools`).toBe(expected);
      expect(names).toContain("read");
    }
  } finally {
    await app?.close(); await gateway.close(); await tools.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew sharing: a bot asks for an app in chat, exports itself as a card, and the CLI copies its results", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-more-"));
  const gateway = await startFakeGateway([], MODELS);
  const tools = await startToolServer();
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    const sidebar = page.getByRole("navigation", { name: "Crew" });

    // A new bot started from a bundled bot ("Start from": the gallery's bots, then saved templates) gets its profile.
    await newFromMenu(page, "New bot");
    const editor = page.getByRole("dialog", { name: "New bot" });
    await editor.getByRole("button", { name: /^Start from/ }).click();
    await page.getByRole("menuitemcheckbox", { name: /^Quinn\b/ }).click();
    await expect(editor.getByRole("textbox", { name: "Name" })).toHaveValue("Quinn");
    await shots(page, testInfo, "share-starting-role");
    await editor.getByRole("button", { name: "Create bot" }).click();
    await expect(sidebar.getByRole("button", { name: "Quinn", exact: true })).toBeVisible();
    expect((await page.evaluate(() => window.desktop.crew.roster())).bots.find((bot) => bot.name === "Quinn")!.personality).toContain("You answer questions with numbers.");

    // The bot asks for an app; the card connects nothing new here, gives Nova access, and continues.
    await page.evaluate((url) => window.desktop.addConnector("Tracker", url), tools.url);
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([
      { calls: [{ name: "request_connector", arguments: { app: "Tracker", reason: "I need the tracker to file the bug." } }] },
      { text: "Connect it and I will continue." },
      { text: "Filed it." },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("File a bug about the login page");
    await input.press("Enter");
    const card = page.getByRole("region", { name: "Connect Tracker" });
    await expect(card).toContainText("I need the tracker to file the bug.", { timeout: 30_000 });
    await expect(page.getByText("Connect it and I will continue.")).toBeVisible({ timeout: 30_000 });
    await shots(page, testInfo, "share-connect-card");
    await card.getByRole("button", { name: "Let Nova use it" }).click();
    await card.getByRole("button", { name: "Continue" }).click();
    await expect(page.getByText("Filed it.")).toBeVisible({ timeout: 30_000 });
    const resumed = gateway.completions().at(-1)!;
    expect(JSON.stringify(resumed.messages)).toContain("I connected Tracker and gave Nova access. Continue.");
    expect(JSON.stringify(resumed.tools)).toContain("search_issues");

    // The bot exports itself: a card with the file's details and its actions.
    gateway.script([{ calls: [{ name: "crew_share", arguments: { action: "export", what: "me" } }] }, { text: "Here is my Crew file." }]);
    await input.fill("Export yourself");
    await input.press("Enter");
    const exported = page.getByRole("region", { name: "Crew file Nova" });
    await expect(exported).toContainText("Not saved yet", { timeout: 30_000 });
    // A custom server is this computer's own setup, so it never travels in a Crew file.
    await expect(exported).not.toContainText("custom-");
    await exported.getByRole("button", { name: "Save as template" }).click();
    await expect(exported).toContainText("Saved");
    await shots(page, testInfo, "share-chat-card");
    await exported.getByRole("button", { name: "Publish to GitHub…" }).click();
    const publish = page.getByRole("dialog", { name: "Publish to your GitHub repository" });
    await expect(publish).toContainText("GitHub is not connected");
    await shots(page, testInfo, "share-publish");
    await page.keyboard.press("Escape");

    // The CLI copies the transcript and the bot's files; apply --prune asks before removing anything.
    gateway.script([{ calls: [{ name: "write", arguments: { path: "report/summary.md", content: "# Summary\n" } }] }, { text: "Wrote the summary." }]);
    await input.fill("Write a summary file");
    await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Wrote the summary.")).toBeVisible({ timeout: 30_000 });
    await stubDialogs(app, {});
    expect(await cli(root, ["login", "--name", "e2e"])).toMatchObject({ code: 0 });
    const out = join(root, "results");
    expect(await cli(root, ["results", "Nova", "--out", out])).toMatchObject({ code: 0 });
    expect(await readFile(join(out, "files", "report", "summary.md"), "utf8")).toBe("# Summary\n");
    expect(await readFile(join(out, "transcript.md"), "utf8")).toContain("Wrote the summary.");
    expect((await cli(root, ["results", "Nova", "--out", out])).code).toBe(2);
    const novaOnly = (await cli(root, ["export", "Nova"])).stdout;
    const pruned = await cli(root, ["apply", "-", "--prune"], novaOnly);
    expect(pruned.code).toBe(2);
    expect(pruned.stderr).toContain("--prune would remove channel Launch team");
    expect(await cli(root, ["apply", "-", "--prune", "--dry-run"], novaOnly)).toMatchObject({ code: 0 });
    expect((await page.evaluate(() => window.desktop.crew.roster())).bots.length).toBe(4);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await tools.close(); await rm(root, { recursive: true, force: true });
  }
});
