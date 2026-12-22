import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS } from "./crew-helpers.js";

const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });

test("Crew day two: the last chat comes back as it was, with nothing open over it", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-relaunch-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await page.evaluate(async () => { await window.desktop.crew.saveBot(null, { name: "Ada", role: "Planner", personality: "", model: "experiential-large", color: "green" }); });
    await page.reload();
    await sidebar(page).getByRole("button", { name: "Ada", exact: true }).click();
    gateway.script([{ text: "See you tomorrow." }]);
    const box = page.getByRole("textbox", { name: "Message" });
    await box.fill("Bye for today"); await box.press("Enter");
    await expect(page.getByText("See you tomorrow.")).toBeVisible({ timeout: 30_000 });
    await app.close(); app = undefined;

    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByText("See you tomorrow.")).toBeVisible()));
    await page.waitForTimeout(1_000);
    // Nothing opens by itself: no dialog, no shortcut sheet, no tip, and the message box is ready.
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await expect(page.getByRole("note", { name: "Tip" })).toHaveCount(0);
    await expect(page.getByRole("textbox", { name: "Message" })).toBeEnabled();
    await page.screenshot({ path: testInfo.outputPath("day-two.png") });

    // At the narrowest window the conversations fold away and come back from their toggle.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(780, 700));
    await page.getByRole("button", { name: "Show conversations" }).click();
    await expect(sidebar(page).getByRole("button", { name: "Ada", exact: true })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("narrow.png") });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: a saved login the system cannot unlock says so, and a new bot asks to sign in instead of failing", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-locked-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await app.close(); app = undefined;
    // A login file the key store cannot read (another machine's, or a store that refuses this app).
    await writeFile(join(root, "app/login.enc"), Buffer.alloc(64, 7), { mode: 0o600 });
    ({ app, page } = await launchCrew(root, gateway, async () => {}));
    await expect(page.getByText(/saved login cannot be unlocked/i).first()).toBeVisible({ timeout: 15_000 });
    await page.keyboard.press("ControlOrMeta+N");
    const dialog = page.getByRole("dialog", { name: "New bot" });
    await dialog.getByRole("textbox", { name: "Name" }).fill("Ada");
    await expect(dialog.getByText("Sign in to pick a model.")).toBeVisible();
    await expect(dialog.getByRole("button", { name: "Create bot" })).toBeDisabled();
    await page.screenshot({ path: testInfo.outputPath("locked-login.png") });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
