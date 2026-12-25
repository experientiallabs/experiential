import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { startFakeCloudAgents } from "../../src/testing/fake-cloud-agents.js";
import { MODELS } from "./crew-helpers.js";
import { launchFirstRun } from "./onboard-walk.js";
import { allText, launchSetup, put } from "./setup-helpers.js";

/** Keys among a command server's arguments, the values an import keeps, which bots get an imported server, and a cloud bot's model name. */
const STDIO = resolve("tests/fixtures/stdio-mcp-server.mjs");
const ARG_KEY = "ghp_onboardArgKeyabcdefghijklmnopqrstu01";
const TYPED_KEY = "sk-live-typedintoargs1234567890abcd";

async function settingsConnectors(app: ElectronApplication, page: Page) {
  const sheet = page.getByRole("dialog", { name: "Settings", exact: true });
  await expect(async () => {
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await expect(sheet).toBeVisible({ timeout: 1_000 });
  }).toPass({ timeout: 15_000 });
  await sheet.getByRole("tab", { name: "Connectors", exact: true }).click();
  return page.getByRole("tabpanel", { name: "Connectors" });
}
const usersOf = (page: Page, name: string) => page.evaluate(async (server) => {
  const [roster, state, rows] = await Promise.all([window.desktop.crew.roster(), window.desktop.state(), window.desktop.connectors()]);
  const id = rows.find((row) => row.name === server)!.id;
  return roster.bots.filter((bot) => state.conversations.find((entry) => entry.id === bot.conversationId)?.connectors?.some((choice) => choice.id === id)).map((bot) => bot.name);
}, name);

test("Credentials: an imported server's argument key is asked masked, kept out of Edit details, and its other values come along; Crew asks which bots get it", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-onboard-cred-args-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    for (const [name, description] of [["reviewer", "Reviews pull requests"], ["writer", "Writes release notes"]]) {
      await put(join(root, ".claude", "agents", `${name}.md`), `---\nname: ${name}\ndescription: ${description}\n---\n\nDo the job.\n`);
    }
    await put(join(root, ".claude.json"), JSON.stringify({ mcpServers: {
      tracker: { type: "stdio", command: "node", args: [STDIO, "--token", ARG_KEY], env: { FIXTURE_REQUIRE: "PORT", PORT: "8080" } },
    } }));
    let page: Page;
    ({ app, page } = await launchSetup(root, gateway, "crew"));
    await page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: /Claude Code/ }).click();
    await page.getByRole("dialog", { name: "Review what comes in" }).getByRole("button", { name: "Import" }).click();
    const done = page.getByRole("dialog", { name: "Brought in" });
    const row = done.locator(".setup-connect-row", { hasText: "tracker" });
    await expect(row.getByRole("status")).toHaveText("Needs a key");
    await row.getByRole("button", { name: "Connect tracker" }).click();
    // Only the key is asked, masked and named after its flag; the port came along.
    const key = row.getByLabel("TOKEN");
    await expect(key).toHaveAttribute("type", "password");
    await expect(row.getByLabel("PORT")).toHaveCount(0);
    await expect(row.getByLabel("FIXTURE_REQUIRE")).toHaveCount(0);
    await key.fill(ARG_KEY);
    await row.getByRole("button", { name: "Save and test" }).click();
    await expect(row.getByRole("status")).toHaveText("Connected", { timeout: 60_000 });
    // Which bots can use it: asked in the row, the first bot ticked, nothing given silently.
    const choice = row.getByRole("group", { name: "Which bots can use tracker?" });
    await expect(choice.getByRole("checkbox", { name: "reviewer" })).toBeChecked();
    await expect(choice.getByRole("checkbox", { name: "writer" })).not.toBeChecked();
    expect(await usersOf(page, "tracker")).toEqual([]);
    await choice.getByRole("button", { name: "Give access" }).click();
    await expect(choice).toHaveCount(0);
    expect(await usersOf(page, "tracker")).toEqual(["reviewer"]);
    await done.getByRole("button", { name: "Continue" }).click();
    await page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Start chatting" }).click();

    // Edit details shows the reference, never the key.
    const panel = await settingsConnectors(app, page);
    const server = panel.getByRole("list", { name: "Your MCP servers" }).getByRole("listitem").filter({ hasText: "tracker" });
    await server.getByRole("button", { name: "More for tracker" }).click();
    await page.getByRole("menuitem", { name: "Edit details" }).click();
    const args = panel.getByRole("textbox", { name: "Arguments, one per line" });
    await expect(args).toHaveValue(new RegExp("--token\\n\\$\\{TOKEN\\}"));
    await expect(panel.getByRole("textbox", { name: "Value of TOKEN" })).toHaveAttribute("type", "password");
    expect(await page.content()).not.toContain(ARG_KEY);
    expect(await allText(join(root, "app")) + await allText(join(root, "config"))).not.toContain(ARG_KEY);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Credentials: a key typed into a new server's arguments is kept masked, and turning on a server no bot uses asks which bots get it", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-onboard-cred-typed-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchSetup(root, gateway, "crew", { EXP_CODE_DESKTOP_ONBOARDING: "off" }));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    await page.getByRole("button", { name: "Create this crew" }).click();
    await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    const panel = await settingsConnectors(app, page);
    await panel.getByRole("button", { name: "Add custom connector" }).click();
    const form = panel.getByRole("form", { name: "Add an MCP server" });
    await form.getByRole("textbox", { name: /Paste the server's link/ }).fill(`node ${STDIO} --api-key=${TYPED_KEY}`);
    await form.getByRole("button", { name: "Add", exact: true }).click();
    const servers = panel.getByRole("list", { name: "Your MCP servers" });
    const row = servers.getByRole("listitem").filter({ hasText: "stdio-mcp-server" });
    await expect(row).toContainText("On · 6 tools", { timeout: 60_000 });
    await row.getByRole("button", { name: "More for stdio-mcp-server" }).click();
    await page.getByRole("menuitem", { name: "Edit details" }).click();
    await expect(panel.getByRole("textbox", { name: "Arguments, one per line" })).toHaveValue(/--api-key=\$\{API_KEY\}/);
    expect(await page.content()).not.toContain(TYPED_KEY);
    await panel.getByRole("button", { name: "Cancel" }).click();

    // Off, then on again with no bot using it: the row asks which bots, the first ticked.
    await row.getByRole("switch", { name: "Turn stdio-mcp-server off" }).click();
    await expect(row.getByText("Off", { exact: true })).toBeVisible();
    await row.getByRole("switch", { name: "Turn stdio-mcp-server on" }).click();
    const choice = row.getByRole("group", { name: "Which bots can use stdio-mcp-server?" });
    const first = (await page.evaluate(() => window.desktop.crew.roster())).bots[0]!.name;
    await expect(choice.getByRole("checkbox", { name: first })).toBeChecked();
    await choice.getByRole("button", { name: "Turn on" }).click();
    await expect(row).toContainText("On · 6 tools", { timeout: 60_000 });
    expect(await usersOf(page, "stdio-mcp-server")).toEqual([first]);
    expect(await allText(join(root, "app")) + await allText(join(root, "config"))).not.toContain(TYPED_KEY);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Cloud: a cloud bot's row names its model as people know it, not by its id", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-onboard-cloud-name-"));
  const gateway = await startFakeGateway([], MODELS);
  const cloud = await startFakeCloudAgents();
  const { app, page } = await launchFirstRun(root, gateway, "crew", { env: { EXP_CODE_DESKTOP_CLOUD_ORIGIN: cloud.origin } });
  try {
    await page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: /Make a cloud agent/ }).click();
    const dialog = page.getByRole("dialog", { name: "New cloud bot" });
    await dialog.getByLabel("Name").fill("Scout");
    await expect(dialog.getByText("Claude Fable 5.1")).toBeVisible();
    await dialog.getByRole("button", { name: "Create" }).click();
    const row = page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: /^Scout/ }).first();
    await expect(row).toContainText("Claude Fable 5.1");
    await expect(row).not.toContainText("claude-fable-5.1");
  } finally { await app.close(); await cloud.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
});
