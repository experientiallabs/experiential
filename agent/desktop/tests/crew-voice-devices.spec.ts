import { expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { feedMicrophone, launchCrew, MODELS, openAppSettings, recordMicrophoneRequests, serveMedia, wav } from "./crew-voice-helpers.js";

test("Crew voice: Settings chooses the microphone; dictation records from it, it survives a restart, and an unplugged one falls back to the default with a notice", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-mic-"));
  const audio = join(root, "speech.wav");
  const clip = wav(1, 3);
  await writeFile(audio, clip);
  const gateway = await startFakeGateway([], MODELS);
  serveMedia(gateway, () => "Dictated from the chosen microphone");
  let app: ElectronApplication | undefined;
  try {
    let launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    let page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));

    // Settings > Voice and media > Microphone: System default first, then this computer's microphones.
    let dialog = await openAppSettings(app, page, "Voice and media");
    await dialog.getByRole("button", { name: /^Microphone: / }).click();
    const menu = page.getByRole("menu", { name: "Microphone" });
    const items = menu.getByRole("menuitemcheckbox");
    await expect(items.first()).toHaveText("System default");
    // The fake capture device lists two microphones besides the system's default alias.
    await expect(items).toHaveCount(3);
    const name = (await items.last().textContent())!.trim();
    await items.last().click();
    await expect(dialog.getByRole("button", { name: `Microphone: ${name}` })).toBeVisible();
    const chosen = await page.evaluate(async () => (await window.desktop.crew.invoke("voice", "settings") as { microphone: string | null }).microphone);
    expect(chosen).toBeTruthy();
    await page.keyboard.press("Escape");

    // Dictation records from that microphone and the words land in the box.
    await feedMicrophone(page, clip);
    const asked = await recordMicrophoneRequests(page);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.click();
    await page.keyboard.press("ControlOrMeta+d");
    await expect(page.getByRole("button", { name: "Stop dictation" })).toBeVisible();
    await page.waitForTimeout(1_200);
    await page.keyboard.press("ControlOrMeta+d");
    await expect(input).toHaveValue("Dictated from the chosen microphone", { timeout: 15_000 });
    expect(await asked()).toEqual([expect.objectContaining({ deviceId: { exact: chosen } })]);

    // A restart keeps the choice.
    await app.close(); app = undefined;
    launched = await launchCrew(root, gateway, audio, false);
    app = launched.app; page = launched.page;
    dialog = await openAppSettings(app, page, "Voice and media");
    await expect(dialog.getByRole("button", { name: `Microphone: ${name}` })).toBeVisible();
    await page.keyboard.press("Escape");

    // A saved microphone that is no longer connected: listed as not connected, and recording uses the default with a notice.
    // (Setup: a microphone saved earlier that this computer no longer has; the window reloads to read it.)
    await page.evaluate(() => window.desktop.crew.invoke("voice", "saveSettings", { microphone: "unplugged-usb-microphone", microphoneLabel: "Desk microphone" }));
    await page.reload();
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    dialog = await openAppSettings(app, page, "Voice and media");
    await expect(dialog.getByRole("button", { name: "Microphone: Desk microphone (not connected)" })).toBeVisible();
    await page.keyboard.press("Escape");
    await feedMicrophone(page, clip);
    const fallback = await recordMicrophoneRequests(page);
    const box = page.getByRole("textbox", { name: "Message" });
    await box.fill("");
    await page.keyboard.press("ControlOrMeta+d");
    await expect(page.locator(".ui-toast").filter({ hasText: "The chosen microphone isn't connected. Recording from the system default." })).toHaveCount(1);
    await page.waitForTimeout(1_200);
    await page.keyboard.press("ControlOrMeta+d");
    await expect(box).toHaveValue("Dictated from the chosen microphone", { timeout: 15_000 });
    const requests = await fallback() as { deviceId?: unknown }[];
    expect(requests).toHaveLength(1);
    expect(requests[0]!.deviceId).toBeUndefined();
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
