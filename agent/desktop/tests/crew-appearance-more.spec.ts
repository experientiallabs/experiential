import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { MODELS, rosterPath, starterCrew } from "./crew-helpers.js";
import { png } from "./crew-voice-helpers.js";

async function launch(root: string, gatewayUrl: string): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gatewayUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gatewayUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
const openSettings = (app: ElectronApplication) => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
const settings = (page: Page) => page.getByRole("dialog", { name: "Settings", exact: true });
const background = (page: Page) => page.evaluate(() => getComputedStyle(document.body).backgroundColor);

test("Crew appearance: a theme duplicated from Paper, edited, exported, removed and put back; your photo; the compact window bar", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-appearance-more-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway.baseUrl));
    await starterCrew(page);
    await openSettings(app);
    const panel = settings(page).getByRole("tabpanel");
    await panel.getByRole("button", { name: /^Colors:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Paper" }).click();

    // Duplicate Paper, set its background, save: the window paints with it.
    await panel.getByRole("button", { name: "Duplicate" }).click();
    const editor = page.getByRole("dialog", { name: "Edit theme" });
    await expect(editor.getByRole("textbox", { name: "Name" })).toHaveValue("Paper copy");
    await editor.getByRole("textbox", { name: "--color-background" }).fill("#123456");
    await editor.getByRole("button", { name: "Save" }).click();
    await expect.poll(() => background(page)).toBe("rgb(18, 52, 86)");
    await page.screenshot({ path: testInfo.outputPath("theme-edited.png") });

    // Export writes the theme as JSON.
    const file = join(root, "exported-theme.json");
    await app.evaluate(({ dialog }, path) => { dialog.showSaveDialog = (async () => ({ canceled: false, filePath: path })) as never; }, file);
    await panel.getByRole("button", { name: "Export", exact: true }).click();
    await expect.poll(() => readFile(file, "utf8").then((text) => JSON.parse(text) as { name: string; tokens: Record<string, string> }, () => null)).toMatchObject({ name: "Paper copy", tokens: { "--color-background": "#123456" } });

    // Remove, then Undo brings it back.
    await panel.getByRole("button", { name: "Remove", exact: true }).first().click();
    await expect.poll(() => background(page)).not.toBe("rgb(18, 52, 86)");
    await page.getByRole("button", { name: "Undo" }).click();
    await expect.poll(() => background(page)).toBe("rgb(18, 52, 86)");

    // Your photo: cropped, shown on the account row, kept as a file (never in the roster), and after a restart.
    const chooser = page.waitForEvent("filechooser");
    await panel.getByRole("button", { name: "Choose photo…" }).click();
    await (await chooser).setFiles({ name: "me.png", mimeType: "image/png", buffer: png(200, [30, 160, 90]) });
    await page.getByRole("dialog", { name: "Crop the picture" }).getByRole("button", { name: "Use picture" }).click();
    await expect(panel.locator("img.crew-photo-avatar")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.locator(".account-trigger img.account-avatar")).toBeVisible();
    expect(await readFile(await rosterPath(root), "utf8")).not.toContain("data:image");

    // The compact frame: after a restart a drag bar spans the top, and its Settings button opens Settings.
    await openSettings(app);
    await panel.getByRole("radiogroup", { name: "Window frame" }).getByRole("radio", { name: "Compact" }).click();
    await page.keyboard.press("Escape");
    await app.close();
    ({ app, page } = await launch(root, gateway.baseUrl));
    await expect(page.locator(".account-trigger img.account-avatar")).toBeVisible();
    const bar = page.getByRole("toolbar", { name: "Window bar" });
    await expect(bar).toBeVisible();
    const box = (await bar.boundingBox())!;
    expect(box.y).toBe(0);
    expect(box.width).toBeGreaterThan(700);
    expect(await bar.evaluate((element) => getComputedStyle(element).getPropertyValue("-webkit-app-region") || (element.style as unknown as Record<string, string>).webkitAppRegion)).toBe("drag");
    await page.screenshot({ path: testInfo.outputPath("compact-bar.png") });
    await bar.getByRole("button", { name: "Settings" }).click();
    await expect(settings(page)).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
