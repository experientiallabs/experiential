import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, newFromMenu, openWorkspaceEntry, starterCrew } from "./crew-helpers.js";
import { openBotSettings, openProfileTab } from "./crew-profile-tabs.js";

const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const row = (page: Page, name: string) => sidebar(page).getByRole("button", { name, exact: true });

/** Crew with the starter crew, run, then closed and cleaned up. */
async function withStarter(prefix: string, run: (page: Page, app: ElectronApplication, root: string, gateway: Awaited<ReturnType<typeof startFakeGateway>>) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), prefix));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(launched.page);
    await run(launched.page, app, root, gateway);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
}
const botOf = (page: Page, name: string) => page.evaluate(async (name) => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === name)!, name);

/** Clicks the application menu item whose label starts with `prefix`, as the native menu does. */
async function clickMenu(app: ElectronApplication, prefix: string): Promise<void> {
  const found = await app.evaluate(({ Menu }, prefix) => {
    const walk = (items: Electron.MenuItem[]): Electron.MenuItem | null => {
      for (const item of items) {
        if (item.label && item.label.replace("…", "").startsWith(prefix) && item.click && item.enabled && item.visible) return item;
        if (item.submenu) { const found = walk(item.submenu.items); if (found) return found; }
      }
      return null;
    };
    const item = walk(Menu.getApplicationMenu()?.items ?? []);
    item?.click();
    return !!item;
  }, prefix);
  expect(found, `app menu item ${prefix}`).toBe(true);
}

test("Crew places: a person with one place adds another from the + menu, names it, opens it and starts a thread there", async ({}, testInfo) => {
  await withStarter("exp-crew-places-", async (page, app, root) => {
    const folder = join(root, "site");
    await mkdir(folder, { recursive: true });
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [path] })) as never; }, folder);
    const places = page.getByRole("navigation", { name: "Places" });
    await expect(places).toHaveCount(0);

    await newFromMenu(page, "Add a place…");
    const add = page.getByRole("dialog", { name: "Add a folder on this computer" });
    await add.getByRole("button", { name: "Choose folder" }).click();
    await expect(add.getByRole("textbox", { name: "Name" })).toHaveValue("site");
    await add.getByRole("button", { name: "Create" }).click();
    const tile = places.getByRole("button", { name: /^site/ });
    await expect(tile).toBeVisible();

    // Its menu: rename, color and showing bots together, kept after a restart.
    await tile.click({ button: "right" });
    let sheet = page.getByRole("dialog", { name: "site place" });
    await sheet.getByRole("button", { name: "Rename" }).click();
    await sheet.getByRole("textbox", { name: "Place name" }).fill("Site");
    await sheet.getByRole("button", { name: "Save" }).click();
    await places.getByRole("button", { name: /^Site/ }).click({ button: "right" });
    sheet = page.getByRole("dialog", { name: "Site place" });
    // A color saves and closes the menu; showing bots together is a switch in the same menu.
    await sheet.getByRole("radio", { name: "Blue" }).click();
    await expect(sheet).toHaveCount(0);
    await places.getByRole("button", { name: /^Site/ }).click({ button: "right" });
    await sheet.getByRole("switch", { name: "Show bots together" }).click();
    await expect(sheet.getByRole("switch", { name: "Show bots together" })).toBeChecked();
    await page.keyboard.press("Escape");
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.places()))).toMatchObject({ together: true, places: [{}, { name: "Site", color: "blue" }] });
    await page.reload();
    await expect(places.getByRole("button", { name: /^Site/ })).toBeVisible();
    await places.getByRole("button", { name: /^Site/ }).click({ button: "right" });
    await expect(sheet.getByRole("switch", { name: "Show bots together" })).toBeChecked();
    await sheet.getByRole("switch", { name: "Show bots together" }).click();
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.places())).together).toBe(false);
    await page.keyboard.press("Escape");

    // A new place opens at once and lists only its bots; its tile again shows every place.
    await expect(places.getByRole("button", { name: /^Site/ })).toHaveAttribute("aria-current", "page");
    await expect(row(page, "Nova")).toHaveCount(0);
    await places.getByRole("button", { name: /^Site/ }).click();
    await expect(row(page, "Nova")).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("places-rail.png") });

    // The message box's + menu starts a thread with Nova in the place.
    await row(page, "Nova").click();
    await page.getByRole("button", { name: "Add", exact: true }).first().click();
    await page.getByRole("menu", { name: "Add", exact: true }).getByRole("menuitem", { name: "Work in a place" }).click();
    await page.getByRole("menu").last().getByRole("menuitemcheckbox", { name: "Site" }).or(page.getByRole("menu").last().getByRole("menuitem", { name: "Site" })).first().click();
    await expect.poll(async () => (await botOf(page, "Nova")).threads.length).toBe(1);
    const thread = (await botOf(page, "Nova")).threads[0];
    await expect.poll(async () => (await page.evaluate(() => window.desktop.state())).conversations.find((entry) => entry.id === thread)?.workspace).toBe(await realpath(folder));
  });
});

test("Crew reach: the Files tab pages a bot's files, the Workspace opens the Team map, and a bot connects an app for itself", async ({}, testInfo) => {
  const tools = await startToolServer();
  try {
    await withStarter("exp-crew-reach-", async (page, _app, _root, gateway) => {
      // 25 files in Nova's folder: the Files tab shows 20, then Show all 25.
      const nova = await botOf(page, "Nova");
      const folder = (await page.evaluate(() => window.desktop.state())).conversations.find((entry) => entry.id === nova.conversationId)!.workspace;
      for (let index = 1; index <= 25; index++) await writeFile(join(folder, `note-${String(index).padStart(2, "0")}.md`), `Note ${index}\n`);
      await row(page, "Nova").click();
      await openProfileTab(page, "Library");
      const panel = page.locator(".crew-bp-body");
      const notes = panel.locator(".files-lib-row").filter({ hasText: /^note-/ });
      await expect(notes).toHaveCount(20);
      await panel.getByRole("button", { name: "Show all 25" }).click();
      await expect(notes).toHaveCount(25);

      // The Team map is a Workspace page.
      await openWorkspaceEntry(page, "Team map");
      await expect(page.getByRole("dialog", { name: "Team map" })).toBeVisible();
      await page.keyboard.press("Escape");
      await expect(page.getByRole("dialog", { name: "Team map" })).toHaveCount(0);

      // Connect an app from Nova: the server added in Settings goes to Nova only.
      await row(page, "Nova").click();
      await openBotSettings(page, "Connectors");
      await page.locator("aside.crew-settings").getByRole("button", { name: "Connect an app…" }).click();
      const connectors = page.getByRole("tabpanel", { name: "Connectors" });
      await connectors.getByRole("button", { name: "Add custom connector" }).click();
      const form = connectors.getByRole("form", { name: "Add an MCP server" });
      await form.getByRole("textbox", { name: /Paste the server's link/ }).fill(tools.url);
      await expect(form.getByRole("status")).toHaveText(/^Ready to add/);
      await form.getByRole("button", { name: "Add", exact: true }).click();
      await expect.poll(async () => (await page.evaluate(() => window.desktop.state())).conversations.find((entry) => entry.id === nova.conversationId)?.connectors?.length ?? 0, { timeout: 30_000 }).toBe(1);
      await page.keyboard.press("Escape");
      await page.screenshot({ path: testInfo.outputPath("bot-connect-app.png") });

      const toolNames = (body: Record<string, unknown>) => ((body.tools ?? []) as { function?: { name?: string }; name?: string }[]).map((tool) => tool.function?.name ?? tool.name ?? "");
      const input = page.getByRole("textbox", { name: "Message" });
      for (const [name, expected] of [["Nova", true], ["Orin", false]] as const) {
        gateway.script([{ text: `${name} done.` }]);
        await row(page, name).click();
        await input.fill("Check the tracker");
        await input.press("Enter");
        await expect(page.getByText(`${name} done.`)).toBeVisible({ timeout: 30_000 });
        expect(toolNames(gateway.completions().at(-1)!).some((tool) => tool.includes("search_issues")), `${name} has the tracker's tools`).toBe(expected);
      }
    });
  } finally { await tools.close(); }
});

test("Crew shell bugs: thread links open the thread, menu Find stays out from behind a dialog, Escape while composing keeps a dialog", async () => {
  await withStarter("exp-crew-shell-bugs-", async (page, app, _root, gateway) => {
    // B30: a link to Nova's thread opens that thread; a link naming another owner still refuses.
    const nova = await botOf(page, "Nova");
    const orin = await botOf(page, "Orin");
    const thread = await page.evaluate((id) => window.desktop.crew.newThread(id), nova.id);
    await page.evaluate((chat) => window.desktop.crew.renameThread(chat, "Launch plan"), thread);
    await row(page, "Orin").click();
    const sent = gateway.completions().length;
    await app.evaluate(({ app }, url) => app.emit("open-url", { preventDefault() {} }, url), `exp-crew://thread/${thread.thread}?owner=${nova.id}`);
    await expect(page.locator("header").getByText("Launch plan")).toBeVisible();
    await expect(page.getByRole("alert")).toHaveCount(0);
    await app.evaluate(({ app }, url) => app.emit("open-url", { preventDefault() {} }, url), `exp-crew://thread/${thread.thread}?owner=${orin.id}`);
    await expect(page.getByRole("alert")).toContainText("That chat is no longer here.");
    expect(gateway.completions().length).toBe(sent);
    await page.getByRole("button", { name: "Dismiss error" }).click();

    // B31: the app menu's Find opens the find bar, but never behind an open dialog.
    await row(page, "Nova").click();
    const find = page.getByRole("textbox", { name: "Find in this conversation" });
    await clickMenu(app, "Find");
    await expect(find).toBeVisible();
    // Escape closes the bar from its field; on a slow machine the field takes focus a moment after it shows.
    await expect(find).toBeFocused();
    await page.keyboard.press("Escape");
    await expect(find).toHaveCount(0);
    await newFromMenu(page, "New bot");
    const dialog = page.locator("dialog[open]");
    await expect(dialog).toHaveCount(1);
    await clickMenu(app, "Find");
    await page.waitForTimeout(300);
    await expect(find).toHaveCount(0);

    // B32: Escape during an input method's composition stays with the composition.
    const field = dialog.locator("input[type=text], input:not([type]), textarea").first();
    await field.click();
    const cdp = await page.context().newCDPSession(page);
    await cdp.send("Input.imeSetComposition", { text: "に", selectionStart: 1, selectionEnd: 1 });
    await page.keyboard.press("Escape");
    await page.waitForTimeout(300);
    await expect(dialog).toHaveCount(1);
    await cdp.send("Input.insertText", { text: "に" });
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);
  });
});

/** A local MCP server with two tools and no sign-in. */
async function startToolServer(): Promise<{ url: string; close(): Promise<void> }> {
  const body = async (request: IncomingMessage) => { let text = ""; for await (const chunk of request) text += chunk; return text; };
  const server: Server = createServer(async (request, response) => {
    if (new URL(request.url ?? "/", "http://x").pathname !== "/mcp") { response.writeHead(404).end(); return; }
    if (request.method === "DELETE") { response.writeHead(204).end(); return; }
    if (request.method !== "POST") { response.writeHead(405).end(); return; }
    const rpc = JSON.parse(await body(request)) as { id?: number; method: string; params: { protocolVersion?: string } };
    if (rpc.id === undefined) { response.writeHead(202).end(); return; }
    const result = rpc.method === "initialize" ? { protocolVersion: rpc.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "tracker", version: "1" } }
      : rpc.method === "tools/list" ? { tools: [{ name: "search_issues", description: "Search issues", inputSchema: { type: "object", properties: {} }, annotations: { readOnlyHint: true } }] }
      : { content: [{ type: "text", text: "ok" }] };
    response.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result }));
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const address = server.address() as { port: number };
  return { url: `http://127.0.0.1:${address.port}/mcp`, close: () => new Promise((done) => { server.closeAllConnections(); server.close(() => done()); }) };
}
