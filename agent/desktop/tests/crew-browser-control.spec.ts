import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import type { Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { allowWhenAsked, botChromium, BROWSER_MODELS, launchBrowserCrew, openNovaBrowser, sendMessage, startTestSite } from "./crew-browser-helpers.js";
import { openProfileTab } from "./crew-profile-tabs.js";

let server: Server;
let site: string;
test.beforeAll(async () => { ({ server, url: site } = await startTestSite()); });
test.afterAll(() => new Promise<void>((done) => server.close(() => done())));
test.skip(!botChromium(), "Needs Playwright's Chromium (npx playwright install chromium).");

async function withBrowserCrew(env: Record<string, string>, body: (page: Page, gateway: FakeGateway, app: ElectronApplication) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-browser-control-"));
  const gateway = await startFakeGateway([], BROWSER_MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchBrowserCrew(root, gateway, env);
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await body(launched.page, gateway, app);
    expect(errors).toEqual([]);
  } finally { await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
}

test("Bot browser: an unused browser closes after the idle time set in Settings, and Open it again brings the page back", async () => {
  test.setTimeout(120_000);
  // One minute of the setting lasts two seconds here, so "3 min" is six seconds.
  await withBrowserCrew({ EXP_CODE_DESKTOP_BROWSER_MINUTE_MS: "2000" }, async (page, _gateway, app) => {
    const { browser, live } = await openNovaBrowser(page, site);

    // Settings > Computer and browser > Close unused browsers after: 3 min.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
    await dialog.getByRole("tab", { name: "Computer and browser", exact: true }).click();
    await dialog.getByRole("button", { name: /^Close unused browsers after:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "3 min", exact: true }).click();
    await expect(dialog.getByRole("button", { name: "Close unused browsers after: 3 min" })).toBeVisible();
    await page.keyboard.press("Escape");

    // Nobody watches it: another bot's chat is open while the time passes.
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Orin", exact: true }).click();
    await expect(browser).toHaveCount(0);
    await page.waitForTimeout(10_000);
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    await openProfileTab(page, "Browser");
    await expect(browser.getByText("This browser closed after it sat unused, to save memory.")).toBeVisible({ timeout: 15_000 });
    await browser.getByRole("button", { name: "Open it again" }).click();
    await expect(live).toBeVisible({ timeout: 30_000 });
    await expect(live).toHaveAttribute("alt", "Live page: Start", { timeout: 20_000 });
  });
});
