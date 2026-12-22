import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { connectorDirectory } from "../src/connector-directory.js";

test("navigates Settings tabs and restores the selected appearance on launch", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-appearance-e2e-"));
  let application: ElectronApplication | undefined;
  const launch = async () => {
    application = await electron.launch({
      // Exercise Electron's native theme instead of Playwright's default light emulation.
      colorScheme: null,
      chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: {
        PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", EXP_CODE_DESKTOP_ONBOARDING: "off", HOME: root, TMPDIR: tmpdir(),
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}),
        ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"),
      },
    });
    return application.firstWindow();
  };
  try {
    let page = await launch();
    await expect(page.getByRole("group", { name: "Appearance" })).toHaveCount(0);
    await page.getByRole("button", { name: "Settings", exact: true }).click();
    const general = page.getByRole("tab", { name: "General" });
    await expect(general).toBeFocused();
    await page.keyboard.press("ArrowDown");
    await expect(page.getByRole("tab", { name: "Account" })).toHaveAttribute("aria-selected", "true");
    await page.keyboard.press("ArrowDown");
    const connectors = page.getByRole("tabpanel", { name: "Connectors" });
    const directory = connectors.getByRole("list", { name: "Connectors" });
    await expect(directory.getByRole("listitem")).toHaveCount(2 + connectorDirectory.length);
    for (const name of ["GitHub", "Slack", "Linear", "Notion"]) await expect(connectors.getByRole("button", { name: "Connect " + name })).toBeDisabled();
    await expect(connectors.getByRole("button", { name: "Add custom connector" })).toBeDisabled();
    // Every listed connector shows its bundled logo, never a monogram.
    await expect(directory.locator(".connector-mark.monogram")).toHaveCount(0);
    await expect.poll(() => directory.locator("img").evaluateAll(images => images.filter(image => (image as HTMLImageElement).naturalWidth > 0).length)).toBe(2 + connectorDirectory.length);
    await connectors.getByRole("searchbox", { name: "Search connectors" }).fill("jira");
    await expect(directory.getByRole("listitem")).toHaveCount(1);
    await expect(directory.getByRole("button", { name: "Connect Atlassian" })).toBeVisible();
    await connectors.getByRole("searchbox", { name: "Search connectors" }).fill("");
    await connectors.getByRole("button", { name: "Docs and research" }).click();
    await expect(directory.getByRole("button", { name: "Connect GitHub" })).toHaveCount(0);
    await expect(directory.getByRole("button", { name: "Connect Microsoft Learn" })).toBeVisible();
    await page.getByRole("tab", { name: "About" }).click();
    await expect(page.getByRole("tabpanel", { name: "About" }).getByText(/^Version \d+\.\d+\.\d+/)).toBeVisible();
    // A click on the backdrop closes the sheet; the Settings menu item (Cmd+,) opens it again.
    await page.mouse.click(4, 4);
    await expect(page.getByRole("dialog", { name: "Settings" })).toHaveCount(0);
    // The closed sheet leaves the page once its close event has run; only then is there nothing open to switch.
    await expect(page.locator(".settings-sheet")).toHaveCount(0);
    await application!.evaluate(({ Menu }) => Menu.getApplicationMenu()!.getMenuItemById("settings")!.click());
    await expect(general).toHaveAttribute("aria-selected", "true");
    await expect(page.getByRole("radio", { name: "System" })).toBeChecked();
    const browserAccess = page.getByRole("switch", { name: "Browser access" });
    await expect(browserAccess).not.toBeChecked();
    await browserAccess.check();
    await expect(browserAccess).toBeChecked();
    await page.getByRole("radio", { name: "Dark" }).check();
    await page.getByRole("button", { name: "Close settings" }).click();
    await expect(page.locator(".sidebar")).toHaveCSS("background-color", "rgb(15, 15, 15)");
    await expect(page.getByRole("button", { name: "Sign in with Experiential" })).toHaveCSS("background-color", "rgb(29, 127, 71)");
    await application!.close();

    page = await launch();
    await page.getByRole("button", { name: "Settings", exact: true }).click();
    const dark = page.getByRole("radio", { name: "Dark" });
    await expect(page.getByRole("switch", { name: "Browser access" })).toBeChecked();
    await page.getByRole("switch", { name: "Browser access" }).uncheck();
    await expect(dark).toBeChecked();
    await expect(page.locator(".app-layout")).toHaveCSS("background-color", "rgb(26, 26, 26)");
    await dark.focus();
    await page.keyboard.press("ArrowLeft");
    await expect(page.getByRole("radio", { name: "Light" })).toBeChecked();
    await expect(page.locator(".sidebar")).toHaveCSS("background-color", "rgb(250, 250, 250)");
    await page.getByRole("button", { name: "Close settings" }).click();
    await expect(page.getByRole("button", { name: "Sign in with Experiential" })).toHaveCSS("background-color", "rgb(20, 130, 69)");
    await page.getByRole("button", { name: "Settings", exact: true }).click();
    await page.getByRole("radio", { name: "System" }).check();
    await expect.poll(() => application!.evaluate(({ nativeTheme }) => nativeTheme.themeSource)).toBe("system");
    const osDark = await application!.evaluate(({ nativeTheme }) => nativeTheme.shouldUseDarkColors);
    await expect.poll(() => page.evaluate(() => matchMedia("(prefers-color-scheme: dark)").matches)).toBe(osDark);
  } finally {
    await application?.close();
    await rm(root, { recursive: true, force: true });
  }
});
