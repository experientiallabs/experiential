import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { existsSync, readdirSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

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

let server: Server;
let site: string;
test.beforeAll(async () => {
  server = createServer((request, response) => {
    const page = (title: string, body: string, headers: Record<string, string> = {}) => { response.writeHead(200, { "content-type": "text/html", ...headers }); response.end(`<title>${title}</title><body style="font: 32px sans-serif; padding: 32px">${body}</body>`); };
    if (request.url === "/login") return page("Signed in", "<h1>Welcome back</h1>", { "set-cookie": "session=abc; Path=/; Max-Age=3600" });
    if (request.url === "/alert") return page("Alert page", "<button onclick=\"alert('Saved!')\" style=\"font-size: 32px\">Save</button>");
    page("Test page", "<h1>Hello from the test page</h1><a href=\"/login\">Sign in</a>");
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  site = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
});
test.afterAll(() => new Promise<void>((done) => server.close(() => done())));

async function launch(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_COMPUTER: "stub", EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE: executable! },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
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
    await page.getByRole("tab", { name: "Browser" }).click();
    await expect(page.getByText("The browser is off for Nova")).toBeVisible();
    await page.getByRole("switch", { name: "Give Nova a built-in browser" }).check();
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
    await expect(browser.getByRole("tab", { name: "Test page" })).toHaveAttribute("aria-selected", "true");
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
    const card = browser.getByRole("dialog", { name: "The page says" });
    await expect(card).toContainText("Saved!", { timeout: 20_000 });
    await page.screenshot({ path: testInfo.outputPath("browser-dialog-card-light.png") });
    await card.getByRole("button", { name: "OK" }).click();
    await expect(card).toHaveCount(0);
    await expect(page.getByText("I pressed Save.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("alert dialog is open");

    // Take control: the bot's next click waits until Hand back, and then does nothing.
    await browser.getByRole("button", { name: "Take control" }).click();
    await expect(browser.getByRole("status").filter({ hasText: "You're using the browser" })).toBeVisible();
    gateway.script([{ calls: [{ name: "browser_click", arguments: { selector: "button", target: "Save button" } }] }, { text: "Done after you handed back." }]);
    const before = gateway.completions().length;
    await send(page, "Press Save again");
    await page.waitForTimeout(2500);
    expect(gateway.completions().length).toBe(before + 1);
    await expect(browser.getByRole("dialog", { name: "The page says" })).toHaveCount(0);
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
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
