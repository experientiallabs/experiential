import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openBotSettings, openProfileTab } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp", supports_image_input: true }));

/** Crew on a simulated screen and, when asked, a simulated container runtime; `fresh` makes the starter crew. */
async function launch(root: string, gateway: FakeGateway, env: Record<string, string>, fresh = true): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_COMPUTER: "stub", ...env },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  if (fresh) {
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    await page.getByRole("button", { name: "Create this crew" }).click();
  }
  await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
  return { app, page };
}

async function withCrew(env: (root: string) => Record<string, string>, body: (page: Page, gateway: FakeGateway, app: ElectronApplication, root: string) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-more-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway, env(root));
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await body(launched.page, gateway, app, root);
    expect(errors).toEqual([]);
  } finally { await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
}

/** Opens Nova's Screen settings and picks where it works. */
async function worksOn(page: Page, place: RegExp) {
  await openBotSettings(page, "Screen");
  await page.getByRole("button", { name: /^Where Nova works:/ }).click();
  await page.getByRole("menuitemcheckbox", { name: place }).click();
}

test("Computer use: missing permissions offer Retry, Not now and the driver's detail; Retry after granting clears them", async () => {
  await withCrew((root) => ({ EXP_CODE_DESKTOP_COMPUTER: "stub-denied", EXP_STUB_COMPUTER_GRANT: join(root, "granted") }), async (page, _gateway, _app, root) => {
    await worksOn(page, /^This Mac/);
    await page.locator("aside.crew-settings").getByRole("region", { name: "Screen", exact: true }).getByRole("button", { name: "Turn on" }).click();
    const permissions = page.getByRole("group", { name: "Permissions" });
    await expect(permissions.getByText("Not granted", { exact: true })).toHaveCount(2);
    // Driver detail says what the driver reported.
    await permissions.getByText("Driver detail").click();
    await expect(permissions).toContainText("Driver: stub");
    await expect(permissions).toContainText("The simulated screen reports that Screen Recording and Accessibility were not granted.");
    // Not now puts the card away; Set up access brings it back.
    await permissions.getByRole("button", { name: "Not now" }).click();
    await expect(permissions).toHaveCount(0);
    await expect(page.getByText("Needs your permission")).toBeVisible();
    await page.getByRole("button", { name: "Set up access" }).click();
    await expect(permissions).toBeVisible();
    // Retry before granting changes nothing; after granting in System Settings (the stub reads a file) the rows go.
    await permissions.getByRole("button", { name: "Retry" }).click();
    await expect(permissions.getByText("Not granted", { exact: true })).toHaveCount(2);
    await writeFile(join(root, "granted"), "");
    await permissions.getByRole("button", { name: "Retry" }).click();
    await expect(permissions).toHaveCount(0);
    await expect(page.getByText("Needs your permission")).toHaveCount(0);
  });
});

test("Computer use: Point and ask adds an area and the whole screen to the next message as chips, which go with it and clear", async () => {
  await withCrew(() => ({}), async (page, gateway) => {
    await worksOn(page, /^This Mac/);
    await page.locator("aside.crew-settings").getByRole("region", { name: "Screen", exact: true }).getByRole("button", { name: "Turn on" }).click();
    await openProfileTab(page, "Screen");
    const point = async () => {
      await page.getByRole("button", { name: "Point and ask", exact: true }).click();
      const dialog = page.getByRole("dialog", { name: "Point and ask" });
      await expect(dialog.getByRole("img", { name: "Your screen" })).toBeVisible({ timeout: 15_000 });
      return dialog;
    };
    // An area: drag over the picture, then Add to message.
    let dialog = await point();
    const box = (await dialog.getByRole("img", { name: "Your screen" }).boundingBox())!;
    await page.mouse.move(box.x + box.width * 0.2, box.y + box.height * 0.2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.6, { steps: 6 });
    await page.mouse.up();
    await dialog.getByRole("button", { name: "Add to message" }).click();
    await expect(dialog).toHaveCount(0);
    const chips = page.getByRole("group", { name: "Screen pictures for the next message" });
    await expect(chips.getByText("Area", { exact: true })).toBeVisible();
    // The whole screen: nothing marked.
    dialog = await point();
    await dialog.getByRole("button", { name: "Add to message" }).click();
    await expect(chips.getByText("Screen", { exact: true })).toBeVisible();
    // Sent with a question: the bot is told about both pictures, and the chips clear.
    gateway.script([{ text: "That is the settings window." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("What is this?");
    await input.press("Enter");
    await expect(page.getByText("That is the settings window.")).toBeVisible({ timeout: 30_000 });
    const sent = JSON.stringify(gateway.completions().at(-1)!.messages);
    expect(sent).toContain("pointed at 2 pictures");
    expect(sent.match(/picture f-[a-z0-9]+-[a-f0-9]{8}/g)?.length ?? 0).toBeGreaterThanOrEqual(2);
    await expect(chips).toHaveCount(0);
  });
});

test("Computer use: a bot's panel opens on the tab it was left on, after switching bots and after a restart", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-more-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let launched = await launch(root, gateway, {});
    app = launched.app;
    let page = launched.page;
    await worksOn(page, /^This Mac/);
    await page.locator("aside.crew-settings").getByRole("region", { name: "Screen", exact: true }).getByRole("button", { name: "Turn on" }).click();
    await openProfileTab(page, "Screen");
    const screenTab = (target: Page) => target.locator(".crew-bp-tabs").getByRole("tab", { name: "Screen", exact: true });
    await expect(screenTab(page)).toHaveAttribute("aria-selected", "true");
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Orin", exact: true }).click();
    await expect(page.locator(".crew-bp-tabs").getByRole("tab", { name: "Activity", exact: true })).toHaveAttribute("aria-selected", "true");
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    await expect(screenTab(page)).toHaveAttribute("aria-selected", "true");
    await app.close(); app = undefined;
    launched = await launch(root, gateway, {}, false);
    app = launched.app; page = launched.page;
    await expect(screenTab(page)).toHaveAttribute("aria-selected", "true", { timeout: 15_000 });
  } finally { await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
});

test("Private desktop: the chat says it is setting up the desktop, and a desktop kept running survives the idle stop that stops another", async () => {
  test.setTimeout(150_000);
  // One minute of the idle setting lasts 200 ms here: the default 30 minutes is six seconds.
  await withCrew((root) => ({ EXP_CODE_DESKTOP_SANDBOX: "stub", EXP_CODE_DESKTOP_SANDBOX_MINUTE_MS: "200", EXP_CODE_DESKTOP_SANDBOX_PICK: join(root, "notes") }), async (page) => {
    await page.evaluate(() => {
      const seen: string[] = [];
      (window as unknown as { __seen: string[] }).__seen = seen;
      new MutationObserver(() => { const text = document.querySelector(".sandbox-setting-up")?.textContent; if (text && !seen.includes(text)) seen.push(text); })
        .observe(document.body, { subtree: true, childList: true, characterData: true });
    });
    const desktopFor = async (name: string) => {
      await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name, exact: true }).click();
      await openBotSettings(page, "Screen");
      await page.getByRole("button", { name: new RegExp(`^Where ${name} works:`) }).click();
      await page.getByRole("menuitemcheckbox", { name: /Private sandbox/ }).click();
      const steps = page.getByRole("region", { name: "Set up the private desktop" });
      const prepare = steps.getByRole("button", { name: "Prepare desktop" });
      if (await prepare.isVisible().catch(() => false)) await prepare.click();
      await steps.getByRole("button", { name: "Create" }).click({ timeout: 15_000 });
      const panel = page.getByRole("region", { name: "Private desktop" });
      await expect(panel.getByText("Running", { exact: true })).toBeVisible({ timeout: 15_000 });
      return panel;
    };
    const nova = await desktopFor("Nova");
    expect(await page.evaluate(() => (window as unknown as { __seen: string[] }).__seen)).toContain("Setting up Nova's desktop");
    await expect(page.locator(".sandbox-setting-up")).toHaveCount(0);
    await nova.getByRole("switch", { name: "Keep Nova's desktop running" }).click();
    await expect(nova.getByRole("switch", { name: "Keep Nova's desktop running" })).toBeChecked();
    const orin = await desktopFor("Orin");
    // Past the idle time: Orin's desktop stops, Nova's keeps running.
    await expect(orin.getByText("Stopped", { exact: true })).toBeVisible({ timeout: 30_000 });
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    await openBotSettings(page, "Screen");
    await expect(page.getByRole("region", { name: "Private desktop" }).getByText("Running", { exact: true })).toBeVisible();
  });
});

test("Show and tell: a floating pill shows while recording, with its time and a Stop that ends the recording", async () => {
  test.setTimeout(120_000);
  await withCrew(() => ({}), async (page, gateway, app) => {
    await worksOn(page, /^This Mac/);
    await page.locator("aside.crew-settings").getByRole("region", { name: "Screen", exact: true }).getByRole("button", { name: "Turn on" }).click();
    await openProfileTab(page, "Screen");
    const section = page.getByRole("region", { name: "Show and tell" });
    await section.getByRole("button", { name: "Record" }).click();
    await expect(section.getByRole("button", { name: "Stop recording" })).toBeVisible();
    let pill: Page | undefined;
    await expect.poll(async () => { for (const window of app.windows()) if (await window.title().catch(() => "") === "Recording") pill = window; return !!pill; }, { timeout: 15_000 }).toBe(true);
    await expect.poll(() => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find((window) => window.title === "Recording")?.isVisible() ?? false)).toBe(true);
    await expect(pill!.getByRole("status")).toHaveText(/^Recording 0:0[1-9]$/, { timeout: 10_000 });
    gateway.script([{ text: "Got the recording." }]);
    await pill!.getByRole("button", { name: "Stop" }).click();
    await expect(section.getByRole("button", { name: "Record" })).toBeVisible({ timeout: 30_000 });
    await expect.poll(() => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().some((window) => window.title === "Recording" && !window.isDestroyed()))).toBe(false);
  });
});
