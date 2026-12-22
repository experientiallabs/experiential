import { _electron as electron, expect, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { existsSync, readdirSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import type { FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openBotSettings, openProfileTab } from "./crew-profile-tabs.js";

export const BROWSER_MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp", supports_image_input: true }));

/** Playwright's installed Chromium runs the bots' browser; the tests never use the user's Chrome. */
export function botChromium(): string | null {
  if (process.env.EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE) return process.env.EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE;
  const root = join(homedir(), process.platform === "darwin" ? "Library/Caches/ms-playwright" : ".cache/ms-playwright");
  if (!existsSync(root)) return null;
  const app = process.platform === "darwin" ? (process.arch === "arm64" ? "chrome-mac-arm64" : "chrome-mac-x64") + "/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing" : "chrome-linux64/chrome";
  for (const folder of readdirSync(root).filter((name) => /^chromium-\d+$/.test(name)).sort().reverse()) {
    if (existsSync(join(root, folder, app))) return join(root, folder, app);
  }
  return null;
}

/** A local test site: a start page with a heading, and a field whose typed text becomes the page's title. */
export async function startTestSite(): Promise<{ server: Server; url: string }> {
  const server = createServer((request, response) => {
    const page = (title: string, body: string) => { response.writeHead(200, { "content-type": "text/html" }); response.end(`<title>${title}</title><body style="font: 32px sans-serif; padding: 32px">${body}</body>`); };
    if (request.url === "/text") return page("Text", "<input id=\"f\" style=\"font-size: 32px; width: 90vw; height: 60vh\" oninput=\"document.title = this.value\">");
    page("Start", "<h1 style=\"margin: 0\">Hello from the start page</h1>");
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  return { server, url: `http://127.0.0.1:${(server.address() as { port: number }).port}` };
}

/** Launches Crew with the bots' browser on Playwright's Chromium, makes the starter crew and opens Nova. */
export async function launchBrowserCrew(root: string, gateway: FakeGateway, env: Record<string, string> = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_COMPUTER: "stub", EXP_CODE_DESKTOP_BOT_BROWSER_EXECUTABLE: botChromium()!, ...env },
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

/** Turns on Nova's built-in browser with its switch, opens the Browser tab and shows `url` (local sites allowed). */
export async function openNovaBrowser(page: Page, url: string): Promise<{ browser: Locator; live: Locator; status: Locator }> {
  await openBotSettings(page, "Browser");
  await page.getByRole("switch", { name: "Give Nova a built-in browser" }).check();
  // The panel gains its Browser tab a moment after the switch (once the roster carries the choice).
  await expect(async () => {
    await openProfileTab(page, "Browser");
    await expect(page.locator(".bb-live")).toHaveCount(1, { timeout: 2000 });
    await expect(page.locator("aside.crew-settings")).toHaveCount(0, { timeout: 500 });
  }).toPass({ timeout: 20_000 });
  // The test site runs on this computer (setup through IPC; the switch itself is covered in crew-browser.spec.ts).
  await page.evaluate(() => window.desktop.crew.invoke("bot-browser", "setSettings", { allowLocal: true }));
  const browser = page.getByRole("region", { name: "Browser", exact: true });
  const live = browser.getByRole("img", { name: /^Live page/ });
  await expect(live).toBeVisible({ timeout: 30_000 });
  const address = browser.getByRole("textbox", { name: "Search or enter address" });
  await address.fill(url);
  await address.press("Enter");
  await expect(live).toHaveAttribute("alt", "Live page: Start", { timeout: 20_000 });
  return { browser, live, status: browser.locator(".bb-control-status") };
}

export async function sendMessage(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}

/** Allows the pending tool approval for the chat, when one shows within the wait. */
export async function allowWhenAsked(page: Page, timeout = 15_000): Promise<void> {
  const review = page.getByRole("region", { name: "Tool approval" });
  await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout }).catch(() => {});
}
