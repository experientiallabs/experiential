import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import type { Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { allowWhenAsked, botChromium, BROWSER_MODELS, launchBrowserCrew, openNovaBrowser, sendMessage, startTestSite } from "./crew-browser-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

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
    // Nova's panel opens on the tab it was left on: Browser.
    await expect(page.locator(".crew-bp-tabs").getByRole("tab", { name: "Browser", exact: true })).toHaveAttribute("aria-selected", "true", { timeout: 15_000 });
    await expect(browser.getByText("This browser closed after it sat unused, to save memory.")).toBeVisible({ timeout: 15_000 });
    await browser.getByRole("button", { name: "Open it again" }).click();
    await expect(live).toBeVisible({ timeout: 30_000 });
    await expect(live).toHaveAttribute("alt", "Live page: Start", { timeout: 20_000 });
  });
});

/** Records every text the control line shows and whether the bot's pointer mark appeared, from now on. */
async function recordControl(page: Page): Promise<() => Promise<{ states: string[]; cursor: boolean }>> {
  await page.evaluate(() => {
    const seen = { states: [] as string[], cursor: false };
    (window as unknown as { __control: typeof seen }).__control = seen;
    const check = () => {
      const text = document.querySelector(".bb-control-status")?.textContent ?? "";
      if (text && seen.states.at(-1) !== text) seen.states.push(text);
      if (document.querySelector(".bb-cursor")) seen.cursor = true;
    };
    new MutationObserver(check).observe(document.body, { subtree: true, childList: true, characterData: true });
  });
  return () => page.evaluate(() => (window as unknown as { __control: { states: string[]; cursor: boolean } }).__control);
}

test("Bot browser: the bot holds control while it acts, its pointer shows where it clicks, and Take control waits for its step", async () => {
  test.setTimeout(150_000);
  await withBrowserCrew({}, async (page, gateway) => {
    const { browser, status } = await openNovaBrowser(page, site);
    // Typing the address held the browser for a moment; it comes back by itself.
    await expect(status).toHaveText("Watching", { timeout: 15_000 });
    const recorded = await recordControl(page);

    // A click: the bot holds the browser and its pointer marks the spot.
    gateway.script([{ calls: [{ name: "browser_click", arguments: { selector: "h1", target: "heading" } }] }, { text: "Clicked it." }]);
    await sendMessage(page, "Click the heading");
    await allowWhenAsked(page);
    await expect(page.getByTestId("rich-markdown").getByText("Clicked it.")).toBeVisible({ timeout: 30_000 });
    const clicked = await recorded();
    expect(clicked.cursor).toBe(true);
    expect(clicked.states).toContain("Nova has control");
    await expect(status).toHaveText("Watching");

    // Take control during the bot's eight second wait: it waits for the step, then the person holds the browser.
    gateway.script([{ calls: [{ name: "browser_wait", arguments: { ms: 8000 } }] }, { text: "Clicked and waited." }]);
    await sendMessage(page, "Now wait a little");
    await allowWhenAsked(page, 3000);
    await expect(status).toHaveText("Nova has control", { timeout: 30_000 });
    await browser.getByRole("button", { name: "Take control" }).click();
    await expect(status).toHaveText("Waiting for Nova to finish...", { timeout: 10_000 });
    await expect(page.getByTestId("rich-markdown").getByText("Clicked and waited.")).toHaveCount(0);
    await expect(status).toHaveText("You have control. It goes back to Nova after 5 minutes without input.", { timeout: 20_000 });
    await expect(page.getByTestId("rich-markdown").getByText("Clicked and waited.")).toBeVisible({ timeout: 20_000 });
    const { states } = await recorded();
    expect(states.indexOf("Nova has control")).toBeGreaterThanOrEqual(0);
    expect(states.indexOf("Waiting for Nova to finish...")).toBeGreaterThan(states.indexOf("Nova has control"));
    await browser.getByRole("button", { name: "Hand back" }).click();
    await expect(status).toHaveText("Watching");
  });
});

test("Bot browser: a wait that starts while the person holds the browser takes control once they hand it back", async () => {
  test.setTimeout(150_000);
  await withBrowserCrew({}, async (page, gateway) => {
    const { browser, status } = await openNovaBrowser(page, site);
    await browser.getByRole("button", { name: "Take control" }).click();
    await expect(status).toHaveText(/^You have control/);
    gateway.script([{ calls: [{ name: "browser_wait", arguments: { ms: 8000 } }] }, { text: "Done waiting here." }]);
    await sendMessage(page, "Wait a little");
    await allowWhenAsked(page, 5000);
    await expect.poll(() => gateway.requests.filter((entry) => entry.path === "/v1/chat/completions").length, { timeout: 15_000 }).toBeGreaterThanOrEqual(1);
    await page.waitForTimeout(1500);
    await browser.getByRole("button", { name: "Hand back" }).click();
    await expect(status).toHaveText("Nova has control", { timeout: 10_000 });
    await expect(page.getByTestId("rich-markdown").getByText("Done waiting here.")).toBeVisible({ timeout: 20_000 });
    await expect(status).toHaveText("Watching");
  });
});

test("Bot browser: the live picture's description follows the page's title as it changes", async () => {
  test.setTimeout(120_000);
  await withBrowserCrew({}, async (page) => {
    const { browser, live } = await openNovaBrowser(page, site);
    const address = browser.getByRole("textbox", { name: "Search or enter address" });
    await address.fill(`${site}/text`);
    await address.press("Enter");
    await expect(live).toHaveAttribute("alt", "Live page: Text", { timeout: 20_000 });
    // The person takes the browser, clicks the field and types: the page sets its title to the text.
    await browser.getByRole("button", { name: "Take control" }).click();
    const box = await live.boundingBox();
    await page.mouse.click(box!.x + 60, box!.y + 40);
    await page.keyboard.type("Draft one");
    await expect(live).toHaveAttribute("alt", "Live page: Draft one", { timeout: 15_000 });
    await expect(browser.getByRole("button", { name: "Browser tabs: Draft one" })).toBeVisible();
  });
});

test("Bot browser: Point at page draws with the pen, undoes and clears, and attaches the drawing to the next message", async () => {
  test.setTimeout(120_000);
  await withBrowserCrew({}, async (page, gateway) => {
    const { browser } = await openNovaBrowser(page, site);
    await browser.getByRole("button", { name: "More browser actions" }).click();
    await page.getByRole("menuitem", { name: "Point at page..." }).click();
    const point = page.getByRole("dialog", { name: "Point at page" });
    const picture = point.getByRole("img", { name: "The page" });
    await expect(picture).toBeVisible({ timeout: 20_000 });
    const tools = point.getByRole("toolbar", { name: "Drawing tools" });
    await tools.getByRole("button", { name: "Pen" }).click();
    await expect(tools.getByRole("button", { name: "Pen" })).toHaveAttribute("aria-pressed", "true");
    const box = (await picture.boundingBox())!;
    const stroke = async (from: number, to: number) => {
      await page.mouse.move(box.x + box.width * from, box.y + box.height * 0.3);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width * to, box.y + box.height * 0.5, { steps: 8 });
      await page.mouse.up();
    };
    await stroke(0.1, 0.4);
    await stroke(0.5, 0.8);
    await expect(point.locator(".screen-draw polyline")).toHaveCount(2);
    await tools.getByRole("button", { name: "Undo" }).click();
    await expect(point.locator(".screen-draw polyline")).toHaveCount(1);
    await tools.getByRole("button", { name: "Clear" }).click();
    await expect(point.locator(".screen-draw polyline")).toHaveCount(0);
    await expect(tools.getByRole("button", { name: "Attach drawing" })).toBeDisabled();
    await stroke(0.2, 0.6);
    await tools.getByRole("button", { name: "Attach drawing" }).click();
    await expect(point).toHaveCount(0);
    const chip = page.getByText("Drawing", { exact: true });
    await expect(chip).toBeVisible();
    gateway.script([{ text: "I see the circled heading." }]);
    await sendMessage(page, "Look at what I drew");
    await expect(page.getByText("I see the circled heading.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toMatch(/my drawing is picture f-[a-z0-9]+-[a-f0-9]{8}/);
    await expect(chip).toHaveCount(0);
  });
});

test("Bot browser: with Record browser steps off, a bot's steps leave no pictures in the chat; on again, they do", async () => {
  test.setTimeout(120_000);
  await withBrowserCrew({}, async (page, gateway) => {
    await openNovaBrowser(page, site);
    await openBotSettings(page, "Browser");
    const record = page.getByRole("switch", { name: "Record browser steps" });
    await expect(record).toBeChecked();
    await record.click();
    await expect(record).not.toBeChecked();
    // The steps card still lists what the bot did; only its pictures are left out.
    const pictures = page.getByRole("region", { name: "Browser steps" }).getByRole("button", { name: /^Open picture/ });
    gateway.script([{ calls: [{ name: "browser_click", arguments: { selector: "h1", target: "heading" } }] }, { text: "Clicked without a picture." }]);
    await sendMessage(page, "Click the heading");
    await allowWhenAsked(page);
    await expect(page.getByText("Clicked without a picture.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("region", { name: "Browser steps" })).toContainText("heading");
    await expect(pictures).toHaveCount(0);
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).not.toMatch(/Step f-/);
    await record.click();
    await expect(record).toBeChecked();
    gateway.script([{ calls: [{ name: "browser_click", arguments: { selector: "h1", target: "heading" } }] }, { text: "Clicked with a picture." }]);
    await sendMessage(page, "Click it again");
    await expect(page.getByText("Clicked with a picture.")).toBeVisible({ timeout: 30_000 });
    await expect(pictures).toHaveCount(1);
  });
});
