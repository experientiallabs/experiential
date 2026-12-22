import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { access, mkdtemp, rm } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { MODELS, starterCrew } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

/** Crew with a throwaway home. `discovery` launches as a new person would (progressive exposure on); `feed` is a fake release feed. */
async function launch(root: string, gateway: FakeGateway, options: { discovery?: boolean; feed?: string; signedIn?: boolean } = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", EXP_CODE_DESKTOP_ONBOARDING: "off",
    ...(options.discovery ? { EXP_CODE_DESKTOP_DISCOVERY: "on" } : {}), ...(options.feed ? { EXP_CODE_DESKTOP_UPDATE_FEED: options.feed } : {}),
  } });
  const credentials = options.signedIn === false ? null : saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" });
  await installTestEncryption(app, root, credentials);
  const page = await app.firstWindow();
  if (credentials) await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}

/** A release feed with one newer desktop release, so an update is on offer. */
async function releaseFeed(): Promise<{ server: Server; feed: string }> {
  const server = createServer((request, response) => {
    if (request.url !== "/releases") { response.statusCode = 404; response.end(); return; }
    response.setHeader("content-type", "application/json");
    const asset = process.platform === "darwin" ? "exp-code-9.0.0-macos-arm64.dmg" : "exp-code-9.0.0-linux-x64.deb";
    response.end(JSON.stringify([{ tag_name: "exp-code-desktop-v9.0.0", name: "exp-code 9.0.0", draft: false, prerelease: false, published_at: "2026-12-10T12:00:00Z", body: "- Faster channels.",
      assets: [asset, `${asset}.sha256`].map((name) => ({ name, size: 1, browser_download_url: `http://127.0.0.1:9/${name}` })) }]));
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  return { server, feed: `http://127.0.0.1:${(server.address() as AddressInfo).port}/releases` };
}

const accountRow = (page: Page) => page.locator(".account-trigger");
const accountMenu = (page: Page) => page.getByRole("menu").filter({ has: page.getByRole("menuitem", { name: "Sign out" }) }).or(page.locator("#account-menu"));
async function accountItem(page: Page, ...path: string[]): Promise<void> {
  await accountRow(page).click();
  for (const name of path) await page.locator("#account-menu").getByRole("menuitem", { name, exact: true }).click();
}
/** What the app would have opened in the browser: the stub records each address. */
async function recordExternal(app: ElectronApplication): Promise<void> {
  await app.evaluate(({ shell }) => {
    const opened: string[] = [];
    (globalThis as unknown as { opened: string[] }).opened = opened;
    shell.openExternal = async (url: string) => { opened.push(url); };
  });
}
const opened = (app: ElectronApplication) => app.evaluate(() => (globalThis as unknown as { opened: string[] }).opened);
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });

test("Crew account menu: Sign out asks, keeps runs going, lands on sign-in and stays signed out after a restart", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-sign-out-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launch(root, gateway));
    let page = await app.firstWindow();
    await starterCrew(page);
    await expect(accountMenu(page)).toHaveCount(0);

    // Cancel changes nothing.
    await accountItem(page, "Sign out");
    const ask = page.getByRole("alertdialog", { name: "Sign out?" });
    await expect(ask).toContainText("Your bots keep running on this computer.");
    await ask.getByRole("button", { name: "Cancel" }).click();
    expect((await page.evaluate(() => window.desktop.state())).connected).toBe(true);

    // A turn already running finishes after signing out.
    gateway.script([{ text: "Finished after you left.", delayMs: 2500 }]);
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    const box = page.getByRole("textbox", { name: "Message" });
    await box.fill("Write the summary");
    await box.press("Enter");
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
    await accountItem(page, "Sign out");
    await page.getByRole("alertdialog", { name: "Sign out?" }).getByRole("button", { name: "Sign out" }).click();
    await expect(page.getByRole("heading", { name: "Sign in to Exp Desktop" })).toBeVisible();
    await expect(page.locator(".account-signed-out")).toBeVisible();
    expect((await page.evaluate(() => window.desktop.state())).connected).toBe(false);
    await expect(access(join(root, "app", "login.enc"))).rejects.toThrow();
    const nova = await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.conversationId);
    await expect.poll(async () => JSON.stringify(await page.evaluate((id) => window.desktop.history(id), nova)), { timeout: 20_000 }).toContain("Finished after you left.");
    await page.screenshot({ path: testInfo.outputPath("signed-out.png") });

    // After a restart the app is still signed out.
    await app.close();
    ({ app } = await launch(root, gateway, { signedIn: false }));
    page = await app.firstWindow();
    await expect(page.locator(".account-signed-out")).toBeVisible();
    expect((await page.evaluate(() => window.desktop.state())).connected).toBe(false);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew account menu: Help (docs, feedback, shortcuts, all help, About), What's new and an update mark", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-help-"));
  const gateway = await startFakeGateway([], MODELS);
  const { server, feed } = await releaseFeed();
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway, { feed }));
    await starterCrew(page);
    await recordExternal(app);

    // Help is a submenu: Back returns to the menu, arrow keys move in and out.
    await accountRow(page).click();
    const menu = page.locator("#account-menu");
    await menu.getByRole("menuitem", { name: "Help", exact: true }).click();
    await expect(menu.getByRole("menuitem", { name: "Docs", exact: true })).toBeVisible();
    await menu.getByRole("menuitem", { name: "Back", exact: true }).click();
    await expect(menu.getByRole("menuitem", { name: "Help", exact: true })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(menu).toHaveCount(0);

    await accountItem(page, "Help", "Docs");
    await accountItem(page, "Help", "Send feedback");
    await expect.poll(() => opened(app!)).toEqual([
      "https://github.com/experientiallabs/experiential/blob/main/docs/reference/exp-code-desktop.md",
      expect.stringMatching(/^https:\/\/github\.com\/experientiallabs\/experiential\/issues\/new\?/),
    ]);
    await accountItem(page, "Help", "Keyboard shortcuts");
    await expect(page.getByRole("dialog", { name: "Keyboard shortcuts" })).toBeVisible();
    await page.keyboard.press("Escape");

    // All help: the docs, that Crew sends no usage data, and diagnostics to copy.
    await accountItem(page, "Help", "All help");
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    const panel = settings.getByRole("tabpanel");
    await expect(panel).toContainText("Crew sends no usage data.");
    await panel.getByRole("button", { name: "Copy diagnostics" }).click();
    await expect.poll(() => app!.evaluate(({ clipboard }) => clipboard.readText())).toContain("\"version\"");
    await page.screenshot({ path: testInfo.outputPath("help-page.png") });
    await page.keyboard.press("Escape");
    await expect(settings).toHaveCount(0);

    // About: the docs, release notes and license.
    await accountItem(page, "Help", "About");
    await settings.getByRole("tabpanel").getByRole("region", { name: "Links" }).or(settings.getByRole("tabpanel")).getByRole("button", { name: "Open" }).nth(2).click();
    await expect.poll(async () => (await opened(app!)).at(-1)).toBe("https://github.com/experientiallabs/experiential/blob/main/LICENSE");
    await page.keyboard.press("Escape");

    // Check for updates checks and shows the result; the newer release then marks the row and its item.
    await expect(accountRow(page)).not.toHaveAttribute("data-marked");
    await accountItem(page, "Check for updates");
    await expect(settings.getByRole("tabpanel").getByRole("status")).toHaveText("Version 9.0.0 is available");
    await page.keyboard.press("Escape");
    await expect(accountRow(page)).toHaveAttribute("data-marked", "true");
    await accountRow(page).click();
    await expect(page.locator("#account-menu").getByRole("menuitem", { name: "Update available" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("account-menu-update.png") });
    await page.locator("#account-menu").getByRole("menuitem", { name: "Update available" }).click();
    await expect(settings.getByRole("tabpanel")).toContainText("9.0.0");
    await page.keyboard.press("Escape");

    // What's new lists the releases.
    await accountItem(page, "What's new");
    await expect(page.getByRole("dialog", { name: "Release notes" })).toContainText("9.0.0");
  } finally {
    await app?.close(); await gateway.close(); server.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew progressive exposure: a new person reaches Sign out, Help, Add a place and the bot's Connect an app", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-reach-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway, { discovery: true }));
    await page.evaluate(async () => { await window.desktop.crew.saveBot(null, { name: "Ada", role: "Planner", personality: "", model: "experiential-large", color: "green" }); });
    await page.reload();
    await expect(sidebar(page).getByRole("button", { name: "Ada", exact: true })).toBeVisible();

    await accountRow(page).click();
    const menu = page.locator("#account-menu");
    for (const name of ["What's new", "Help", "Check for updates", "Sign out"]) await expect(menu.getByRole("menuitem", { name, exact: true })).toBeVisible();
    await page.keyboard.press("Escape");

    await sidebar(page).getByRole("button", { name: "New", exact: true }).click();
    await expect(page.getByRole("menuitem", { name: "Add a place…" })).toBeVisible();
    await page.keyboard.press("Escape");
    await page.keyboard.press("ControlOrMeta+K");
    const palette = page.getByRole("dialog", { name: "Command palette" });
    await palette.getByRole("combobox").fill("place");
    await expect(palette.getByRole("option", { name: "Add a place for your bots" })).toBeVisible();
    // One place: no rail to show or hide yet.
    await expect(palette.getByRole("option", { name: "Places", exact: true })).toHaveCount(0);
    await page.keyboard.press("Escape");

    // The bot's settings from its sidebar menu (the right panel waits for its first work).
    await sidebar(page).getByRole("button", { name: "Ada", exact: true }).click({ button: "right" });
    await page.getByRole("menuitem", { name: /^Settings/ }).click();
    await openBotSettings(page, "Connectors");
    await expect(page.locator("aside.crew-settings").getByRole("button", { name: "Connect an app…" })).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
