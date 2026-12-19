import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
  return { app, page };
}

test("Crew board waits with automatic starts while the account has no credits; the meeting calendar setting", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-notices-"));
  const gateway = await startFakeGateway([], MODELS);
  // The account's balance: granted minus used, in dollars (one credit is one cent).
  gateway.setRead("/api/v1/credits", { data: { total_credits: 5, total_usage: 5 } });
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const sidebar = page.getByRole("navigation", { name: "Crew" });

    // A card handed to Orin would start on its own; with no credits left it waits and the board says why.
    await sidebar.getByRole("button", { name: /^Board/ }).click();
    const board = page.getByRole("region", { name: "Board", exact: true });
    await board.getByRole("button", { name: "New card", exact: true }).click();
    const create = page.getByRole("dialog", { name: "New card" });
    await create.getByLabel("Title").fill("Summarize the market notes");
    await create.getByRole("button", { name: /^Owner/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Orin" }).click();
    await create.getByRole("button", { name: "Add card" }).click();
    await expect(board.getByRole("status").filter({ hasText: "Automatic starts wait until you add credits." })).toBeVisible({ timeout: 30_000 });
    await expect(board.getByRole("region", { name: "To do" }).getByRole("button", { name: "Summarize the market notes", exact: true })).toBeVisible();
    expect(gateway.completions()).toHaveLength(0);
    await page.keyboard.press("Escape");
    await expect(sidebar.getByRole("button", { name: /^Board/ })).toContainText("Automatic starts wait");

    // The meeting calendar setting: off until a calendar is chosen; a bot without one says so.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    await settings.getByRole("tab", { name: "Memory and skills" }).click();
    const offer = settings.getByRole("switch", { name: "Offer notes when a meeting starts" });
    await expect(offer).toBeDisabled();
    await settings.getByRole("button", { name: /^Calendar of:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Nova" }).click();
    await expect(settings.getByText("Nova has no calendar connected. Connect one in its connectors.")).toBeVisible({ timeout: 30_000 });
    await expect(offer).not.toBeChecked();
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
