import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway, type FakeTurn } from "../../src/testing/fake-gateway.js";
import { openBotSettings } from "./crew-profile-tabs.js";
import { allowIfAsked, bodies, launchCrew, LISTING, MODELS, openAppSettings, png, serveMedia, wav } from "./crew-voice-helpers.js";

async function withMedia(body: (page: Page, gateway: FakeGateway, app: ElectronApplication) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-media-"));
  const audio = join(root, "quiet.wav");
  await writeFile(audio, wav(0, 2));
  const gateway = await startFakeGateway([], MODELS);
  serveMedia(gateway, () => "");
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await body(launched.page, gateway, app);
    expect(errors).toEqual([]);
  } finally { await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); }
}
async function ask(page: Page, gateway: FakeGateway, text: string, turns: FakeTurn[], done: string) {
  gateway.script(turns);
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
  await expect.poll(async () => { await allowIfAsked(page); return page.getByTestId("rich-markdown").getByText(done).count(); }, { timeout: 30_000 }).toBe(1);
}
const toolsOf = (gateway: FakeGateway) => JSON.stringify(gateway.completions().at(-1)!.tools);

test("Crew media: Edit image puts the picture on the next message, and a reply makes no more pictures than Settings allows", async () => {
  await withMedia(async (page, gateway, app) => {
    await ask(page, gateway, "Draw a ball", [{ calls: [{ name: "generate_image", arguments: { prompt: "a red ball" } }] }, { text: "Here is the ball." }], "Here is the ball.");
    const card = page.getByRole("figure", { name: /^Generated image/ });
    await card.hover();
    await card.getByRole("button", { name: "More" }).click();
    await page.getByRole("menuitem", { name: "Edit image" }).click();
    const strip = page.getByRole("generic", { name: "Pictures for the next message" }).or(page.locator(".crew-attachments"));
    await expect(strip.getByRole("button", { name: /^Remove / })).toBeVisible({ timeout: 10_000 });
    const input = page.getByRole("textbox", { name: "Message" });
    await expect(input).toHaveValue("");
    await expect(input).toBeFocused();
    await ask(page, gateway, "make it night", [{ text: "Made it night." }], "Made it night.");
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("attachments/");

    // Settings > Images and video: one picture per reply. A reply that asks for two gets one.
    const dialog = await openAppSettings(app, page, "Voice and media");
    await dialog.getByRole("button", { name: /^Images per reply:/ }).click();
    await page.getByRole("menu", { name: "Images per reply" }).getByRole("menuitemcheckbox", { name: "1", exact: true }).click();
    await page.keyboard.press("Escape");
    const before = gateway.requests.filter((entry) => entry.path === "/v1/images/generations").length;
    await ask(page, gateway, "Two pictures please", [
      { calls: [{ name: "generate_image", arguments: { prompt: "a cat" } }] },
      { calls: [{ name: "generate_image", arguments: { prompt: "a dog" } }] },
      { text: "Only one was allowed." },
    ], "Only one was allowed.");
    expect(gateway.requests.filter((entry) => entry.path === "/v1/images/generations").length).toBe(before + 1);
    await expect(page.getByRole("alert", { name: "The image wasn't made." })).toHaveCount(1);
  });
});

test("Crew voice: the default voice says who uses it, the video models show their price a second, and voice notes off leaves out speak", async () => {
  await withMedia(async (page, gateway, app) => {
    gateway.setModels([...MODELS, { id: "veo-3", object: "model", created: 0, owned_by: "exp" }]);
    gateway.setRead("/api/v1/models", { data: [...LISTING.data, { id: "veo-3", architecture: { input_modalities: ["text"], output_modalities: ["video"] } }] });
    gateway.setRead("/api/models/veo-3/providers", { model_id: "m", slug: "veo-3", providers: [{ unit_prices: { kind: "video_second", rates: { "": 50_000_000 } } }] });
    let dialog = await openAppSettings(app, page, "Voice and media");
    await expect(dialog.getByText("Every bot uses it.")).toBeVisible();
    await dialog.getByRole("button", { name: /^Video model:/ }).click();
    await expect(page.getByRole("menu", { name: "Video model" }).getByRole("menuitemcheckbox", { name: "veo-3 · 5 credits a second" })).toBeVisible();
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");

    // Nova gets her own voice: the default voice's line names her, and her Voice tab says she has her own.
    await openBotSettings(page, "Voice");
    const tab = page.locator(".crew-voice-tab");
    await expect(tab.getByText("Nova speaks in your default voice, Thalia. Pick another to give it its own.")).toBeVisible();
    await tab.getByRole("button", { name: /^Nova's voice: / }).click();
    await page.getByRole("searchbox", { name: "Search voices for Nova" }).fill("luna");
    await page.getByRole("listbox", { name: "Nova's voice" }).getByRole("button", { name: "Luna", exact: true }).click();
    await expect(tab.getByText("Nova speaks in its own voice.")).toBeVisible();
    dialog = await openAppSettings(app, page, "Voice and media");
    await expect(dialog.getByText("Bots with their own voice keep it: Nova.")).toBeVisible();
    await page.keyboard.press("Escape");

    // speak says how long its clip runs; with voice notes off neither speak nor send_voice_note is offered.
    await ask(page, gateway, "Say hello", [{ calls: [{ name: "speak", arguments: { text: "Hello there." } }] }, { text: "Said it." }], "Said it.");
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("It runs 0.4 s.");
    expect(toolsOf(gateway)).toContain("\"speak\"");
    await openBotSettings(page, "Voice");
    await page.locator(".crew-voice-tab").getByRole("switch", { name: "Voice notes" }).click();
    await expect(page.locator(".crew-voice-tab").getByRole("switch", { name: "Voice notes" })).not.toBeChecked();
    await ask(page, gateway, "Anything new?", [{ text: "Nothing new." }], "Nothing new.");
    expect(toolsOf(gateway)).not.toContain("\"speak\"");
    expect(toolsOf(gateway)).not.toContain("send_voice_note");
  });
});

test("Crew voice: Read replies aloud speaks a reply while it is still arriving", async () => {
  await withMedia(async (page, gateway) => {
    await openBotSettings(page, "Voice");
    await page.locator(".crew-voice-tab").getByRole("switch", { name: "Read replies aloud" }).click();
    await page.keyboard.press("Escape");
    const first = "The first part is ready.\n\n", second = "The second part follows.\n\n", third = "The last part closes it.";
    gateway.script([{ text: first + second + third, pieces: [first, second, third], pieceGapMs: 2_500 }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Tell me in three parts");
    await input.press("Enter");
    // The first part is spoken before the last part has even arrived.
    await expect.poll(() => bodies(gateway, "/v1/audio/speech").map((body) => String(body.input)), { timeout: 20_000 }).toContain("The first part is ready.");
    await expect(page.getByTestId("rich-markdown").getByText("The last part closes it.")).toHaveCount(0);
    await expect(page.getByTestId("rich-markdown").getByText("The last part closes it.")).toBeVisible({ timeout: 20_000 });
    await expect.poll(() => bodies(gateway, "/v1/audio/speech").map((body) => String(body.input)), { timeout: 20_000 }).toContain("The last part closes it.");
  });
});

test("Crew voice: the voice set-up dialog says the voice is ready and links to the bot's voice settings", async () => {
  await withMedia(async (page, gateway) => {
    await page.evaluate(() => window.desktop.crew.invoke("voice", "saveSettings", { defaultVoice: null }));
    await page.reload();
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    await ask(page, gateway, "Hi", [{ text: "Hello." }], "Hello.");
    await page.getByRole("button", { name: "Call Nova" }).click();
    const setup = page.getByRole("dialog", { name: "Give Nova a voice" });
    await expect(setup.getByRole("status")).toHaveText("Voice is ready. You can call Nova now.");
    await setup.getByRole("button", { name: "All voice settings" }).click();
    await expect(setup).toHaveCount(0);
    await expect(page.locator(".crew-voice-tab")).toBeVisible();
  });
});

test("Crew voice: a voice note with every reply is made by the app and shows under the reply", async () => {
  await withMedia(async (page, gateway, app) => {
    const dialog = await openAppSettings(app, page, "Voice and media");
    const every = dialog.getByRole("switch", { name: "Voice note with every reply" });
    await every.click();
    await expect(every).toBeChecked();
    await page.keyboard.press("Escape");
    await ask(page, gateway, "What is next?", [{ text: "Next is the launch review on Friday." }], "Next is the launch review on Friday.");
    // The model was not asked to send it: the app spoke the reply itself.
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("The app sends the user a spoken copy of each of your replies");
    await expect.poll(() => bodies(gateway, "/v1/audio/speech").map((body) => String(body.input)), { timeout: 20_000 }).toContain("Next is the launch review on Friday.");
    const note = page.getByRole("region", { name: "Voice note" });
    await expect(note).toBeVisible({ timeout: 15_000 });
    await note.getByText("Transcript").click();
    await expect(note).toContainText("Next is the launch review on Friday.");
  });
});

test("Crew media: the backup image model makes a picture when the image model fails, and the full view zooms", async () => {
  await withMedia(async (page, gateway, app) => {
    const dialog = await openAppSettings(app, page, "Voice and media");
    await dialog.getByRole("button", { name: /^Backup image model:/ }).click();
    await page.getByRole("menu", { name: "Backup image model" }).getByRole("menuitemcheckbox", { name: "flux-pro" }).click();
    await expect(dialog.getByRole("button", { name: "Backup image model: flux-pro" })).toBeVisible();
    await page.keyboard.press("Escape");
    gateway.onPost((request) => {
      if (request.path === "/v1/images/generations") return (request.body as { model?: string }).model === "flux-pro"
        ? { status: 200, body: { created: 0, data: [{ b64_json: png(96, [30, 90, 200]).toString("base64") }] } } : { status: 502, body: { error: { message: "upstream down" } } };
      return { status: 200, raw: wav(0.4, 0), contentType: "audio/wav" };
    });
    await ask(page, gateway, "Draw a lighthouse", [{ calls: [{ name: "generate_image", arguments: { prompt: "a lighthouse" } }] }, { text: "Drawn with the backup." }], "Drawn with the backup.");
    const card = page.getByRole("figure", { name: /^Generated image/ });
    await expect(card).toBeVisible();
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("so the backup image model flux-pro did");

    // The full view zooms with its buttons, double click and the - key.
    await card.getByRole("button", { name: /^Open / }).click();
    const viewer = page.locator("dialog.ui-media");
    const picture = viewer.locator("img.ui-media-content");
    await expect(viewer.getByText("100%")).toBeVisible();
    await viewer.getByRole("button", { name: "Zoom in" }).click();
    await expect(viewer.getByText("150%")).toBeVisible();
    await expect(picture).toHaveAttribute("style", /scale\(1\.5\)/);
    await picture.dblclick();
    await expect(viewer.getByText("100%")).toBeVisible();
    await picture.dblclick();
    await expect(viewer.getByText("200%")).toBeVisible();
    await page.keyboard.press("-");
    await expect(viewer.getByText("150%")).toBeVisible();
    await viewer.getByRole("button", { name: "Zoom out" }).click();
    await expect(viewer.getByText("100%")).toBeVisible();
    await expect(viewer.getByRole("button", { name: "Zoom out" })).toBeDisabled();
  });
});
