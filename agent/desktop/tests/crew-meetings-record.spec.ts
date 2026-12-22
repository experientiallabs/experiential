import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { composerAction } from "./crew-chat-helpers.js";
import { feedMicrophone, launchCrew, MODELS, serveMedia, wav } from "./crew-voice-helpers.js";

async function withRecorder(body: (page: Page, gateway: FakeGateway, app: ElectronApplication) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-meetings-"));
  const audio = join(root, "speech.wav");
  const clip = wav(1, 1);
  await writeFile(audio, clip);
  const gateway = await startFakeGateway([], MODELS);
  serveMedia(gateway, () => "We agreed to ship on Friday.");
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await feedMicrophone(launched.page, clip);
    await body(launched.page, gateway, app);
    expect(errors).toEqual([]);
  } finally { await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
}
const transcriptions = (gateway: FakeGateway) => gateway.requests.filter((entry) => entry.path === "/v1/audio/transcriptions").length;

test("Meeting notes: Record from a chat shows a card with the timer and Stop, then Transcribing, then the note", async () => {
  test.setTimeout(120_000);
  await withRecorder(async (page, gateway) => {
    await composerAction(page, "Record meeting notes");
    const card = page.getByRole("region", { name: "Meeting recording" });
    await expect(card.getByRole("status")).toHaveText(/^Recording, 0:0[1-9]$/, { timeout: 15_000 });
    await page.waitForTimeout(2_000);
    await card.getByRole("button", { name: "Stop" }).click();
    await expect(card).toContainText("Recording stopped.", { timeout: 30_000 });
    expect(transcriptions(gateway)).toBeGreaterThanOrEqual(1);
    await card.getByRole("button", { name: "Open note" }).click();
    await expect(page.getByText("We agreed to ship on Friday.").first()).toBeVisible({ timeout: 15_000 });
  });
});

test("Meeting notes: a recording whose transcription fails says so on its card and can be sent again", async () => {
  test.setTimeout(120_000);
  await withRecorder(async (page, gateway) => {
    let fail = true;
    gateway.onPost((request) => request.path === "/v1/audio/transcriptions"
      ? fail ? { status: 500, body: { error: { message: "transcriber down" } } } : { status: 200, body: { text: "Second try worked." } }
      : { status: 200, raw: wav(0.4, 0), contentType: "audio/wav" });
    await composerAction(page, "Record meeting notes");
    const card = page.getByRole("region", { name: "Meeting recording" });
    await expect(card.getByRole("status")).toHaveText(/^Recording, /, { timeout: 15_000 });
    await page.waitForTimeout(2_000);
    await card.getByRole("button", { name: "Stop" }).click();
    await expect(card.getByRole("alert")).toHaveText("Transcription failed", { timeout: 30_000 });
    fail = false;
    await card.getByRole("button", { name: "Try again" }).click();
    await expect(card).toContainText("Recording stopped.", { timeout: 30_000 });
  });
});

test("Meeting notes: what_changed compares two versions for a bot, sentence by sentence", async () => {
  await withRecorder(async (page, gateway) => {
    gateway.script([{ calls: [{ name: "what_changed", arguments: { before_text: "We ship on Monday. Ana owns the review.", after_text: "We ship on Friday. Ana owns the review. Leo writes the notes." } }] }, { text: "Two things changed." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("What changed in the plan?");
    await input.press("Enter");
    await expect(page.getByText("Two things changed.")).toBeVisible({ timeout: 30_000 });
    const result = JSON.stringify(gateway.completions().at(-1)!.messages);
    expect(result).toContain("We ship on Friday.");
    expect(result).toContain("Leo writes the notes.");
    expect(result).toContain("We ship on Monday.");
  });
});
