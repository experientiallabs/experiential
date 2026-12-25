import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { installTestEncryption } from "./credentials.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";
import { openChannelSettings } from "./crew-profile-tabs.js";

const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const openSettings = (app: ElectronApplication) => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
async function say(page: Page, text: string) {
  const box = page.getByRole("textbox", { name: "Message" });
  // The channel's settings save just before this can re-render the box and drop a fill made in that moment: fill until it holds.
  await expect(async () => { await box.fill(text); await expect(box).toHaveValue(text, { timeout: 500 }); }).toPass({ timeout: 10_000 });
  await box.press("Enter");
}
const idle = (page: Page) => expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 30_000 });

test("Crew settings: helper and backup models, page scope lines, a page that failed to load, the account glance", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-models-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (p) => expect(p.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await starterCrew(page);
    await openSettings(app);
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    // The Account page at a glance.
    await settings.getByRole("tab", { name: "Account", exact: true }).click();
    await expect(settings.getByRole("tabpanel")).toContainText("2 ready");
    await expect(settings.getByRole("tabpanel")).toContainText("0 connected");
    // Bots and chat: "Applies to every bot", the helper model and its Test, the backup model.
    await settings.getByRole("tab", { name: "Chat", exact: true }).or(settings.getByRole("tab", { name: /^Chat/ })).first().click();
    await expect(settings.locator(".settings-scope")).toHaveText("Applies to every bot");
    const panel = settings.getByRole("tabpanel");
    await panel.getByRole("button", { name: /^Helper model/ }).click();
    await page.getByRole("menu", { name: "Helper model" }).getByRole("menuitemcheckbox", { name: /experiential-large/i }).or(page.getByRole("menu", { name: "Helper model" }).getByRole("menuitem", { name: /large/i })).first().click();
    gateway.script([{ status: 500, error: "helper is down" }]);
    await panel.getByRole("button", { name: "Test" }).click();
    await expect(panel.getByRole("alert")).toContainText("helper is down");
    gateway.script([{ text: "OK" }]);
    await panel.getByRole("button", { name: "Test" }).click();
    await expect(panel.getByRole("status").filter({ hasText: "Works" })).toBeVisible();
    expect(gateway.completions().at(-1)!.model).toBe("experiential-large");
    await panel.getByRole("button", { name: /^Backup model/ }).click();
    await page.getByRole("menu", { name: "Backup model" }).getByRole("menuitemcheckbox", { name: /small/i }).or(page.getByRole("menu", { name: "Backup model" }).getByRole("menuitem", { name: /small/i })).first().click();
    await expect.poll(() => page.evaluate(() => window.desktop.crew.invoke("app-models", "get"))).toEqual({ helper: "experiential-large", backup: "experiential-small", hiddenFamilies: [] });
    await page.screenshot({ path: testInfo.outputPath("models-settings.png") });

    // Notifications: "Saved on this computer"; when its data fails to load it says so, and Try again reads it.
    await app.evaluate(({ ipcMain }) => {
      const handlers = (ipcMain as unknown as { _invokeHandlers: Map<string, (...args: unknown[]) => unknown> })._invokeHandlers;
      const original = handlers.get("desktop:crew-shell:status")!;
      (globalThis as unknown as { failStatus: boolean }).failStatus = true;
      handlers.set("desktop:crew-shell:status", async (...args: unknown[]) => { if ((globalThis as unknown as { failStatus: boolean }).failStatus) throw new Error("not ready"); return original(...args); });
    });
    await settings.getByRole("tab", { name: "Notifications", exact: true }).click();
    await expect(settings.locator(".settings-scope")).toHaveText("Saved on this computer");
    await expect(panel.getByRole("alert")).toContainText("These settings didn't load.");
    await app.evaluate(() => { (globalThis as unknown as { failStatus: boolean }).failStatus = false; });
    await panel.getByRole("button", { name: "Try again" }).click();
    await expect(panel.getByRole("alert")).toHaveCount(0);
    await expect(panel.locator(".settings-row").first()).toBeVisible();
    await page.keyboard.press("Escape");

    // The helper model routes a channel message no one was named in; a failing first model moves to the backup.
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    await openChannelSettings(page, "Room");
    const room = page.locator("aside.crew-settings").getByRole("region", { name: "Room", exact: true });
    await room.getByRole("button", { name: /^Who responds: / }).click();
    await page.getByRole("menu", { name: "Who responds" }).getByRole("menuitemcheckbox", { name: /^Pick automatically/ }).click();
    let before = gateway.completions().length;
    gateway.script([{ text: '{"choice":"__lead__","probability":0.9}' }, { text: "Lead answers." }]);
    // The routing model is the helper model chosen above.
    expect(await page.evaluate(() => window.desktop.crew.invoke("rooms", "routing"))).toMatchObject({ enabled: true, model: "experiential-large" });
    await expect.poll(() => page.evaluate(async () => (await window.desktop.crew.roster()).channels[0]!.responder)).toBe("auto");
    await say(page, "anything new?");
    await idle(page);
    // The routing request (it lists the "__everyone__" choice) asks that model. Routing has 1.5 s to answer
    // and the lead answers otherwise (by design, shown in Room settings); on a busy machine the request can be
    // cut before it reaches the gateway, so only a request that arrived is checked here.
    const router = gateway.completions().slice(before).find((body) => JSON.stringify(body.messages).includes("__everyone__"));
    if (router) expect(router.model).toBe("experiential-large");
    else expect(await page.evaluate(async () => ((await window.desktop.crew.invoke("rooms", "state", (await window.desktop.crew.roster()).channels[0]!.id)) as { routingProblem?: string }).routingProblem)).toContain("did not answer in time");

  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew models: a turn whose model fails moves to the app's backup model", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-backup-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (p) => expect(p.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await starterCrew(page);
    await openSettings(app);
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    await settings.getByRole("tab", { name: /^Chat/ }).first().click();
    await settings.getByRole("tabpanel").getByRole("button", { name: /^Backup model/ }).click();
    await page.getByRole("menu", { name: "Backup model" }).getByRole("menuitemcheckbox", { name: /small/i }).first().click();
    await expect.poll(() => page.evaluate(() => window.desktop.crew.invoke("app-models", "get"))).toMatchObject({ backup: "experiential-small" });
    await page.keyboard.press("Escape");
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    const before = gateway.completions().length;
    gateway.script([{ status: 503, error: "upstream overloaded" }, { text: "Backup answered." }, { text: "Hello" }]);
    await say(page, "Hello");
    await expect(page.getByText("Backup answered.")).toBeVisible({ timeout: 60_000 });
    expect(gateway.completions().slice(before).filter((body) => body.tools).map((body) => body.model)).toEqual(["experiential-large", "experiential-small"]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew sign-in: a saved sign-in this computer cannot unlock offers a reset that leads to sign-in", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-locked-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
      PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" } });
    // Bytes no key on this computer opens.
    await installTestEncryption(app, root, Buffer.from("not an encrypted sign-in at all, just garbage bytes"));
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByRole("alert")).toContainText("cannot be");
    await page.getByRole("button", { name: "Reset saved sign-in" }).click();
    await expect(page.getByRole("heading", { name: "Sign in to Exp Desktop" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Reset saved sign-in" })).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
