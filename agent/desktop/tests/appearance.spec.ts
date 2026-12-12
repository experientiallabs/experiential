import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

test("navigates Settings tabs and restores the selected appearance on launch", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-appearance-e2e-"));
  let application: ElectronApplication | undefined;
  const launch = async () => {
    application = await electron.launch({
      // Exercise Electron's native theme instead of Playwright's default light emulation.
      colorScheme: null,
      chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
      env: {
        PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(),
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
    await page.getByRole("tab", { name: "General" }).focus();
    await page.keyboard.press("ArrowRight");
    const connectors = page.getByRole("tabpanel", { name: "Connectors" });
    await expect(connectors.getByRole("listitem")).toHaveCount(2);
    await expect(connectors.getByRole("list")).toHaveCSS("overflow-y", "auto");
    await expect(connectors.getByRole("button", { name: "Connect GitHub" })).toBeDisabled();
    await expect(connectors.getByRole("button", { name: "Connect Slack" })).toBeDisabled();
    await expect.poll(() => connectors.locator("img").evaluateAll(images => images.every(image => (image as HTMLImageElement).naturalWidth > 0))).toBe(true);
    await page.keyboard.press("ArrowLeft");
    await expect(page.getByRole("radio", { name: "System" })).toBeChecked();
    const browserAccess = page.getByRole("switch", { name: "Browser access" });
    await expect(browserAccess).not.toBeChecked();
    await browserAccess.check();
    await expect(browserAccess).toBeChecked();
    await page.getByRole("radio", { name: "Dark" }).check();
    await page.getByRole("button", { name: "Close settings" }).click();
    await expect(page.locator(".sidebar")).toHaveCSS("background-color", "rgb(15, 15, 15)");
    await expect(page.getByRole("button", { name: "Sign in with Experiential" })).toHaveCSS("background-color", "rgb(182, 247, 200)");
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
    await expect(page.getByRole("button", { name: "Sign in with Experiential" })).toHaveCSS("background-color", "rgb(22, 138, 73)");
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
