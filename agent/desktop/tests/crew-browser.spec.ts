import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { existsSync, readdirSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { binaryCookies, writeFirefoxProfile } from "../src/main/crew/browser/cookie.fixture.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openBotSettings, openProfileTab } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp", supports_image_input: true }));

/** Playwright's installed Chromium runs the bots' browser; the tests never use the user's Chrome. */
function chromium(): string | null {
  if (process.env.EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE) return process.env.EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE;
  const root = join(homedir(), process.platform === "darwin" ? "Library/Caches/ms-playwright" : ".cache/ms-playwright");
  if (!existsSync(root)) return null;
  const app = process.platform === "darwin" ? (process.arch === "arm64" ? "chrome-mac-arm64" : "chrome-mac-x64") + "/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing" : "chrome-linux64/chrome";
  for (const folder of readdirSync(root).filter((name) => /^chromium-\d+$/.test(name)).sort().reverse()) {
    if (existsSync(join(root, folder, app))) return join(root, folder, app);
  }
  return null;
}
const executable = chromium();

/** A 1×1 green PNG. */
const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYPj/HwADAgH/eL9GtQAAAABJRU5ErkJggg==", "base64");

let server: Server;
let site: string;
test.beforeAll(async () => {
  server = createServer((request, response) => {
    const page = (title: string, body: string, headers: Record<string, string> = {}) => { response.writeHead(200, { "content-type": "text/html", ...headers }); response.end(`<title>${title}</title><body style="font: 32px sans-serif; padding: 32px">${body}</body>`); };
    if (request.url === "/login") return page("Signed in", "<h1>Welcome back</h1>", { "set-cookie": "session=abc; Path=/; Max-Age=3600" });
    if (request.url === "/alert") return page("Alert page", "<button onclick=\"alert('Saved!')\" style=\"font-size: 32px\">Save</button>");
    if (request.url === "/pic.png") { response.writeHead(200, { "content-type": "image/png" }); response.end(PNG); return; }
    if (request.url === "/image") return page("Image page", "<img alt=\"Green\" src=\"/pic.png\" style=\"position: absolute; left: 0; top: 0; width: 400px; height: 400px\">");
    if (request.url === "/copy") return page("Copy page", "<button onclick=\"navigator.clipboard.writeText('Order 42')\" style=\"font-size: 32px\">Copy order</button>");
    if (request.url === "/noframe") return page("Private page", "<h1>Not in a panel</h1>", { "x-frame-options": "DENY" });
    page("Test page", "<h1>Hello from the test page</h1><a href=\"/login\">Sign in</a>");
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  site = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
});
test.afterAll(() => new Promise<void>((done) => server.close(() => done())));

async function launch(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_COMPUTER: "stub", EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE: executable! },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
  // The new crew opens its channel when it is made; open Nova after that, or the channel would replace it.
  await expect(page.getByRole("heading", { name: "Launch team is ready" })).toBeVisible();
  await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
  return { app, page };
}

async function send(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}

test.skip(!executable, "Needs Playwright's Chromium (npx playwright install chromium).");

test("Bot browser: live page, address bar, take control, steps in the transcript, signed-in sites and a page dialog", async ({}, testInfo) => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-browser-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await openBotSettings(page, "Browser");
    // The switch is the one way to turn it on: no second "off" line with its own Turn on button.
    await expect(page.getByRole("switch", { name: "Give Nova a built-in browser" })).not.toBeChecked();
    await expect(page.getByText("The browser is off for Nova")).toHaveCount(0);
    await page.getByRole("switch", { name: "Give Nova a built-in browser" }).check();
    // With its browser on, Browser is a live tab of Nova's panel.
    // The panel gains its Browser tab a moment after the switch; until then the settings section shows.
    await expect(async () => {
      await openProfileTab(page, "Browser");
      await expect(page.locator(".bb-live")).toHaveCount(1, { timeout: 2000 });
      await expect(page.locator("aside.crew-settings")).toHaveCount(0, { timeout: 500 });
    }).toPass({ timeout: 20_000 });
    // The test page runs on this computer: let bot browsers open local sites.
    await page.evaluate(() => window.desktop.crew.invoke("bot-browser", "setSettings", { allowLocal: true }));

    // The live page fills the panel; the address bar navigates it.
    const browser = page.getByRole("region", { name: "Browser", exact: true });
    const live = browser.getByRole("img", { name: /^Live page/ });
    await expect(live).toBeVisible({ timeout: 30_000 });
    const address = browser.getByRole("textbox", { name: "Search or enter address" });
    await address.fill(site);
    await address.press("Enter");
    await expect(live).toHaveAttribute("alt", "Live page: Test page", { timeout: 20_000 });
    await expect(browser.getByRole("button", { name: "Browser tabs: Test page" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("browser-live-light.png") });

    // Signed-in sites: the page's cookie shows; Sign out removes it.
    await address.fill(`${site}/login`);
    await address.press("Enter");
    await expect(live).toHaveAttribute("alt", "Live page: Signed in", { timeout: 20_000 });
    const sites = page.getByRole("list", { name: "Signed-in sites" });
    await expect(sites).toContainText("127.0.0.1", { timeout: 10_000 });
    await sites.getByRole("button", { name: "Sign out of 127.0.0.1" }).click();
    await expect(page.getByText("Not signed in to any site.")).toBeVisible();

    // A page dialog the bot opens shows as a card in the panel; the user answers it.
    await address.fill(`${site}/alert`);
    await address.press("Enter");
    await expect(live).toHaveAttribute("alt", "Live page: Alert page", { timeout: 20_000 });
    gateway.script([{ calls: [{ name: "browser_click", arguments: { selector: "button", target: "Save button" } }] }, { text: "I pressed Save." }]);
    await send(page, "Press Save");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    // The page's question docks above the message box with the other asks.
    const card = page.getByRole("dialog", { name: "The page says" });
    await expect(card).toContainText("Saved!", { timeout: 20_000 });
    await page.screenshot({ path: testInfo.outputPath("browser-dialog-card-light.png") });
    await card.getByRole("button", { name: "OK" }).click();
    await expect(card).toHaveCount(0);
    await expect(page.getByText("I pressed Save.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("alert dialog is open");

    // Take control: the bot's next click waits until Hand back, and then does nothing.
    await browser.getByRole("button", { name: "Take control" }).click();
    await expect(browser.getByRole("status").filter({ hasText: "You have control" })).toBeVisible();
    gateway.script([{ calls: [{ name: "browser_click", arguments: { selector: "button", target: "Save button" } }] }, { text: "Done after you handed back." }]);
    const before = gateway.completions().length;
    await send(page, "Press Save again");
    await page.waitForTimeout(2500);
    expect(gateway.completions().length).toBe(before + 1);
    await expect(page.getByRole("dialog", { name: "The page says" })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("browser-take-control-light.png") });
    await browser.getByRole("button", { name: "Hand back" }).click();
    await expect(page.getByText("Done after you handed back.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("Nothing was done");

    // A screenshot step shows in the transcript with its picture, and the model sees it.
    gateway.script([{ calls: [{ name: "browser_screenshot", arguments: {} }] }, { text: "Here is the page." }]);
    await send(page, "Show me the page");
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Here is the page.")).toBeVisible({ timeout: 30_000 });
    const steps = page.getByRole("region", { name: "Browser steps" }).last();
    await expect(steps.getByRole("button", { name: "Open picture: Looked at the page" })).toBeVisible();
    await expect(steps.locator("img")).toHaveCount(1);
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("data:image/jpeg");
    await page.screenshot({ path: testInfo.outputPath("browser-transcript-light.png") });

    // Point at page: a pick goes into the message box as a chip, and its text goes with the next message.
    await browser.getByRole("button", { name: "More browser actions" }).click();
    await page.getByRole("menuitem", { name: "Point at page..." }).click();
    const point = page.getByRole("dialog", { name: "Point at page" });
    const picture = point.getByRole("img", { name: "The page" });
    await expect(picture).toBeVisible({ timeout: 20_000 });
    const box = (await picture.boundingBox())!;
    await page.mouse.move(box.x + 10, box.y + 10);
    await page.mouse.down();
    await page.mouse.move(box.x + 120, box.y + 80);
    await page.mouse.up();
    await point.getByRole("button", { name: "Add to message" }).click();
    await expect(point).toHaveCount(0);
    const chip = page.getByText("Area", { exact: true });
    await expect(chip).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("browser-pick-chip-light.png") });
    gateway.script([{ text: "That is the heading." }]);
    await send(page, "What is this?");
    await expect(page.getByText("That is the heading.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("I pointed at the area from");
    await expect(chip).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

/** The first folder under `root` whose name passes `test` (fixtures land in the app's data folder). */
function findFolder(root: string, test: (name: string) => boolean, depth = 6): string | null {
  if (depth < 0 || !existsSync(root)) return null;
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const name = entry.name;
    const path = join(root, name);
    if (test(name)) return path;
    const found = findFolder(path, test, depth - 1);
    if (found) return found;
  }
  return null;
}

test("Bot browser: floating window, extensions, the image menu, native pages with the framing notice, and Firefox and Safari sign-ins", async ({}, testInfo) => {
  test.setTimeout(180_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-browser-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    // Fixture browsers in the test's own home folder: a Firefox profile, and on macOS Safari's cookie file.
    const later = Math.round(Date.now() / 1000) + 86_400;
    await writeFirefoxProfile(process.platform === "darwin" ? join(root, "Library", "Application Support", "Firefox") : join(root, ".mozilla", "firefox"), "t1.default-release",
      [{ domain: ".github.com", name: "user_session", value: "from-firefox", expires: later, secure: true, httpOnly: true }]);
    if (process.platform === "darwin") {
      await mkdir(join(root, "Library", "Cookies"), { recursive: true });
      await writeFile(join(root, "Library", "Cookies", "Cookies.binarycookies"), binaryCookies([{ domain: ".example.org", name: "sid", value: "from-safari", expires: later, secure: true }]));
    }
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await openBotSettings(page, "Browser");
    await page.getByRole("switch", { name: "Give Nova a built-in browser" }).check();
    // With its browser on, Browser is a live tab of Nova's panel.
    // The panel gains its Browser tab a moment after the switch; until then the settings section shows.
    await expect(async () => {
      await openProfileTab(page, "Browser");
      await expect(page.locator(".bb-live")).toHaveCount(1, { timeout: 2000 });
      await expect(page.locator("aside.crew-settings")).toHaveCount(0, { timeout: 500 });
    }).toPass({ timeout: 20_000 });
    await page.evaluate(() => window.desktop.crew.invoke("bot-browser", "setSettings", { allowLocal: true }));
    const browser = page.getByRole("region", { name: "Browser", exact: true });
    const live = browser.getByRole("img", { name: /^Live page/ });
    await expect(live).toBeVisible({ timeout: 30_000 });
    const address = browser.getByRole("textbox", { name: "Search or enter address" });
    const go = async (path: string, title: string) => { await address.fill(`${site}${path}`); await address.press("Enter"); await expect(live).toHaveAttribute("alt", `Live page: ${title}`, { timeout: 20_000 }); };
    await go("/image", "Image page");

    // Extensions: none yet; one the profile holds is listed and its popup opens in a new tab.
    const openExtensions = async () => {
      await browser.getByRole("button", { name: "More browser actions" }).click();
      await page.getByRole("menuitem", { name: "Extensions" }).click();
      // The submenu is the second menu on screen (ui/Menu labels a submenu with its parent's label).
      return page.getByRole("menu").nth(1);
    };
    await expect(await openExtensions()).toContainText("No extensions in this profile");
    // Escape closes the submenu, then the menu; one more would close Nova's settings, where the browser is.
    await page.keyboard.press("Escape");
    if (await page.getByRole("menu").count()) await page.keyboard.press("Escape");
    await expect(page.getByRole("menu")).toHaveCount(0);
    const data = findFolder(join(root, "app"), (name) => name === "bot-browser")!;
    const profile = findFolder(join(data, "profiles"), (name) => name.startsWith("bot-"), 0)!;
    expect(profile).toBeTruthy();
    const extension = join(profile, "Default", "Extensions", "a".repeat(32), "1.0_0");
    await mkdir(extension, { recursive: true });
    await writeFile(join(extension, "manifest.json"), JSON.stringify({ name: "Notes", version: "1.0", manifest_version: 3, action: { default_popup: "popup.html" } }));
    const extensions = await openExtensions();
    await expect(extensions).toContainText("Notes");
    await page.screenshot({ path: testInfo.outputPath("browser-extensions-light.png") });
    await extensions.getByRole("menuitem", { name: "Open its popup page" }).click();
    const tabs = browser.getByRole("button", { name: /^Browser tabs:/ });
    await tabs.click();
    await expect(page.getByRole("menu", { name: "Browser tabs" }).getByRole("menuitemcheckbox")).toHaveCount(2, { timeout: 10_000 });
    await page.getByRole("menuitemcheckbox", { name: "Image page" }).click();
    await expect(live).toHaveAttribute("alt", "Live page: Image page", { timeout: 10_000 });

    // The image menu: right click on the page's picture, Save image puts it in the bot's folder.
    const box = (await live.boundingBox())!;
    await page.mouse.click(box.x + 200 * box.width / 1280, box.y + 200 * box.height / 800, { button: "right" });
    const imageMenu = page.getByRole("menu", { name: "Image" });
    await expect(imageMenu.getByRole("menuitem", { name: "Copy image" })).toBeVisible({ timeout: 10_000 });
    await expect(imageMenu.getByRole("menuitem", { name: "Open image in a new tab" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("browser-image-menu-light.png") });
    await imageMenu.getByRole("menuitem", { name: "Save image" }).click();
    await expect(page.getByText("Downloaded pic.png")).toBeVisible({ timeout: 10_000 });
    const files = join(data, "files");
    const saved = readdirSync(files).map((name) => join(files, name, "pic.png")).find((path) => existsSync(path))!;
    expect((await readFile(saved)).equals(PNG)).toBe(true);

    // Picture in picture: a floating window of its own shows the live page, with Take control and Close.
    const opened = app.waitForEvent("window");
    await browser.getByRole("button", { name: "More browser actions" }).click();
    await page.getByRole("menuitem", { name: "Pop out" }).click();
    const pip = await opened;
    await expect(pip.locator("#page")).toHaveAttribute("src", /^data:image\/jpeg;base64,/, { timeout: 15_000 });
    await expect(pip.locator("#title")).toHaveText("Nova's browser");
    await pip.screenshot({ path: testInfo.outputPath("browser-pip.png") });
    await pip.getByRole("button", { name: "Take control" }).click();
    await expect(browser.getByRole("status").filter({ hasText: "You have control" })).toBeVisible();
    await expect(pip.getByRole("button", { name: "Hand back" })).toBeVisible();
    await pip.getByRole("button", { name: "Hand back" }).click();
    await expect(browser.getByRole("status").filter({ hasText: "You have control" })).toHaveCount(0);
    expect(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find((window) => window.webContents.getURL().startsWith("data:"))?.isAlwaysOnTop())).toBe(true);
    const closed = pip.waitForEvent("close");
    await pip.getByRole("button", { name: "Close the floating view" }).click();
    await closed;
    await browser.getByRole("button", { name: "More browser actions" }).click();
    await expect(page.getByRole("menuitem", { name: "Pop out" })).toBeVisible();
    await page.keyboard.press("Escape");

    // Native pages: the page itself over the panel; a site that refuses framing shows the notice and the live picture.
    await page.evaluate(() => window.desktop.crew.invoke("bot-browser", "setSettings", { nativePages: true }));
    await address.fill(site);
    await address.press("Enter");
    await expect(browser.getByRole("img", { name: /native page$/ })).toBeVisible({ timeout: 20_000 });
    await expect.poll(() => app!.evaluate(({ webContents }, url) => webContents.getAllWebContents().some((contents) => contents.getURL() === url), `${site}/`), { timeout: 15_000 }).toBe(true);
    await page.screenshot({ path: testInfo.outputPath("browser-native-light.png") });
    await address.fill(`${site}/noframe`);
    await address.press("Enter");
    await expect(browser.getByText("This site doesn't allow being shown in a panel; open it in the bot's browser instead.")).toBeVisible({ timeout: 20_000 });
    await expect(live).toHaveAttribute("alt", "Live page: Private page", { timeout: 20_000 });
    await page.screenshot({ path: testInfo.outputPath("browser-framing-notice-light.png") });
    await page.evaluate(() => window.desktop.crew.invoke("bot-browser", "setSettings", { nativePages: false }));

    // Import a sign-in from the fixture Firefox profile, and on macOS from Safari's cookie file.
    await browser.getByRole("button", { name: "More browser actions" }).click();
    await page.getByRole("menuitem", { name: "Import a sign-in..." }).click();
    const dialog = page.getByRole("dialog", { name: "Import a sign-in" });
    const from = dialog.getByRole("button", { name: /^From:/ });
    await from.click();
    await page.getByRole("menuitemcheckbox", { name: "Firefox · default-release" }).click();
    await dialog.getByRole("textbox").fill("github.com");
    await dialog.getByRole("button", { name: "Import" }).click();
    await expect(dialog.getByText("Imported 1 cookie for github.com.")).toBeVisible({ timeout: 15_000 });
    await page.screenshot({ path: testInfo.outputPath("browser-import-firefox-light.png") });
    if (process.platform === "darwin") {
      await dialog.getByRole("button", { name: "Done" }).click();
      await browser.getByRole("button", { name: "More browser actions" }).click();
      await page.getByRole("menuitem", { name: "Import a sign-in..." }).click();
      await dialog.getByRole("button", { name: /^From:/ }).click();
      await page.getByRole("menuitemcheckbox", { name: "Safari · Default" }).click();
      await dialog.getByRole("textbox").fill("example.org");
      await dialog.getByRole("button", { name: "Import" }).click();
      await expect(dialog.getByText("Imported 1 cookie for example.org.")).toBeVisible({ timeout: 15_000 });
    }
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Bot browser: text a page copied comes to the person as a card, and its Copy puts it on the clipboard (B1)", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-browser-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    await openBotSettings(page, "Browser");
    await page.getByRole("switch", { name: "Give Nova a built-in browser" }).check();
    await openProfileTab(page, "Browser");
    await page.evaluate(() => window.desktop.crew.invoke("bot-browser", "setSettings", { allowLocal: true }));
    const browser = page.getByRole("region", { name: "Browser", exact: true });
    const live = browser.getByRole("img", { name: /^Live page/ });
    await expect(live).toBeVisible({ timeout: 30_000 });
    const address = browser.getByRole("textbox", { name: "Search or enter address" });
    await address.fill(`${site}/copy`);
    await address.press("Enter");
    await expect(live).toHaveAttribute("alt", "Live page: Copy page", { timeout: 20_000 });
    await app.evaluate(({ clipboard }) => clipboard.clear());
    gateway.script([{ calls: [{ name: "browser_click", arguments: { selector: "button", target: "Copy order" } }] }, { text: "I copied the order." }]);
    await send(page, "Copy the order number");
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    const card = page.getByRole("status", { name: "The page copied text" }).first();
    await expect(card).toContainText("Order 42", { timeout: 20_000 });
    await card.getByRole("button", { name: "Copy", exact: true }).click();
    await expect.poll(() => app!.evaluate(({ clipboard }) => clipboard.readText())).toBe("Order 42");
    await expect(page.getByText("Could not copy")).toHaveCount(0);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
