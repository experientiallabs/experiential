import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { MODELS, starterCrew } from "./crew-helpers.js";

async function launch(root: string, gatewayUrl: string, env: Record<string, string> = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gatewayUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", ...env } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gatewayUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
const openSettings = (app: ElectronApplication) => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
async function chooseLanguage(app: ElectronApplication, page: Page, tab: string, language: string) {
  await openSettings(app);
  await page.getByRole("tab", { name: tab, exact: true }).click();
  await page.getByRole("button", { name: /^(Language|Sprache|Taal):/ }).click();
  await page.getByRole("menuitemcheckbox", { name: language }).click();
  await page.keyboard.press("Escape");
}
const menuShape = (app: ElectronApplication) => app.evaluate(({ Menu }) => {
  const roles: string[] = [], labels: string[] = [];
  const walk = (items: Electron.MenuItem[]) => { for (const item of items) { if (item.role) roles.push(String(item.role).toLowerCase()); labels.push(item.label); if (item.submenu) walk(item.submenu.items); } };
  walk(Menu.getApplicationMenu()?.items ?? []);
  return { roles, labels };
});
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });

test("Crew app shell: the menus have the standard items in the window's language, and a crashed page comes back", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-app-menu-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway.baseUrl));
    await starterCrew(page);
    const english = await menuShape(app);
    for (const role of ["close", "windowmenu", "pasteandmatchstyle", "delete", "undo", "redo", "minimize", "zoom"]) expect(english.roles).toContain(role);
    if (process.platform === "darwin") for (const role of ["hide", "hideothers", "unhide", "front"]) expect(english.roles).toContain(role);
    expect(english.labels).toEqual(expect.arrayContaining(["Edit", "Window", "Paste and Match Style"]));
    await chooseLanguage(app, page, "General", "Deutsch");
    await expect.poll(async () => (await menuShape(app!)).labels).toEqual(expect.arrayContaining(["Bearbeiten", "Fenster", "Einsetzen und Stil anpassen"]));

    // The page process crashes: the window reloads it and the log says so once.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.forcefullyCrashRenderer());
    // The page in the window is new: ask the window itself, then read the shell's log through it.
    await expect.poll(() => app!.evaluate(({ BrowserWindow }) => {
      const contents = BrowserWindow.getAllWindows()[0]!.webContents;
      return contents.isCrashed() ? -1 : contents.executeJavaScript("document.querySelectorAll('nav[aria-label=\"Crew\"]').length");
    }), { timeout: 10_000 }).toBe(1);
    const log = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.executeJavaScript("window.desktop.crew.invoke('shell', 'log')")) as { message: string }[];
    expect(log.filter((entry) => entry.message.includes("page process ended"))).toHaveLength(1);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew app shell: bots' commands find what the login shell puts on PATH", async () => {
  test.skip(!["darwin", "linux"].includes(process.platform), "Login shells are a macOS and Linux matter.");
  const root = await mkdtemp(join(tmpdir(), "exp-crew-login-path-"));
  const gateway = await startFakeGateway([], MODELS);
  const shell = join(root, "fake-login-shell");
  await writeFile(shell, '#!/bin/sh\nPATH="/opt/fake:$PATH"; export PATH\nshift\nexec /bin/sh -c "$1"\n');
  await chmod(shell, 0o755);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway.baseUrl, { PATH: "/usr/bin:/bin", SHELL: shell }));
    await starterCrew(page);
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: "bash", arguments: { command: "echo $PATH" } }] }, { text: "Printed it." }]);
    const box = page.getByRole("textbox", { name: "Message" });
    await box.fill("Print your PATH");
    await box.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review.or(page.getByText("Printed it."))).toBeVisible({ timeout: 30_000 });
    if (await review.isVisible()) await review.getByRole("button", { name: /^Allow/ }).first().click();
    await expect(page.getByText("Printed it.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("/opt/fake");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew languages: Dutch renders the window, and a failed turn's Inbox line follows the language", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-languages-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway.baseUrl));
    await starterCrew(page);
    await chooseLanguage(app, page, "General", "Nederlands");
    await expect(sidebar(page).getByRole("button", { name: "Start", exact: true })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.lang)).toBe("nl");

    // German: Nova's turn fails at the gateway; the Inbox says so in German.
    await chooseLanguage(app, page, "Algemeen", "Deutsch");
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script(Array.from({ length: 8 }, () => ({ status: 500, error: "upstream exploded" })));
    const box = page.getByRole("textbox", { name: "Nachricht" });
    await box.fill("Mach etwas");
    await box.press("Enter");
    await expect(page.getByRole("button", { name: "Erneut versuchen" }).or(page.getByRole("button", { name: /^Wiederholen|^Erneut/ })).first()).toBeVisible({ timeout: 60_000 });
    await page.keyboard.press("ControlOrMeta+Shift+I");
    const inbox = page.getByRole("complementary", { name: "Posteingang" }).or(page.getByRole("complementary", { name: "Inbox" }));
    await expect(inbox.first()).toContainText("Fehlgeschlagen");
    await expect(inbox.first()).not.toContainText("upstream exploded");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
