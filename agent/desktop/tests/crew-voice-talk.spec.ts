import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { feedMicrophone, launchCrew, MODELS, openAppSettings, serveMedia, wav } from "./crew-voice-helpers.js";

/** The talk panel's window, once it exists. */
async function talkPanel(app: ElectronApplication): Promise<Page> {
  let found: Page | undefined;
  await expect.poll(async () => {
    for (const page of app.windows()) if (await page.title().catch(() => "") === "Talk") found = page;
    return !!found;
  }, { timeout: 15_000 }).toBe(true);
  return found!;
}
const visible = (app: ElectronApplication) => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find((window) => window.title === "Talk")?.isVisible() ?? false);

test("Crew talk key: holding Control+Shift in any app talks to the open chat; a panel shows what was heard and the answer, and opens the chat", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-talk-"));
  const audio = join(root, "speech.wav");
  const clip = wav(1, 1);
  await writeFile(audio, clip);
  const flags = join(root, "held-keys");
  await writeFile(flags, "");
  const gateway = await startFakeGateway([], MODELS);
  serveMedia(gateway, () => "What is on my list today");
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio, true, { EXP_CODE_DESKTOP_NATIVE_HELPER: resolve("tests/fixtures/fake-native-helper.mjs"), EXP_FAKE_HELPER_FLAGS: flags });
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));

    // Settings > Voice and media > Talk from any app (the key helper is there).
    const dialog = await openAppSettings(app, page, "Voice and media");
    const talk = dialog.getByRole("switch", { name: "Talk from any app" });
    await expect(talk).toBeEnabled();
    await talk.click();
    await expect(talk).toBeChecked();
    await page.keyboard.press("Escape");
    await feedMicrophone(page, clip);

    // Hold the keys (as another app would see them): the panel listens.
    gateway.script([{ text: "Three meetings and the launch review." }]);
    await writeFile(flags, "control,shift");
    const panel = await talkPanel(app);
    await expect(panel.getByRole("status")).toHaveText("Listening", { timeout: 10_000 });
    await expect.poll(() => visible(app!)).toBe(true);
    await page.waitForTimeout(1_200);
    // Let go: the words go to Nova and the answer shows in the panel.
    await writeFile(flags, "");
    await expect(panel.getByText("You: What is on my list today")).toBeVisible({ timeout: 15_000 });
    await expect(panel.getByText("Three meetings and the launch review.")).toBeVisible({ timeout: 30_000 });
    await expect(panel.getByRole("status")).toHaveText("Answered");
    await expect(page.locator(".crew-msg-user .crew-bubble").filter({ hasText: "What is on my list today" })).toBeVisible();

    // Clicking the panel opens that chat in the app and puts the panel away.
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Orin", exact: true }).click();
    // (The panel never navigates: its link is caught, so the click waits for no page load.)
    await panel.getByRole("link", { name: "Open the chat with Nova" }).click({ noWaitAfter: true });
    await expect.poll(() => visible(app!)).toBe(false);
    await expect(page.locator(".crew-msg-user .crew-bubble").filter({ hasText: "What is on my list today" })).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
