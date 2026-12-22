import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { deflateSync } from "node:zlib";
import { startFakeGateway, type FakeGateway, type FakeTurn, type PostAnswer, type RecordedRequest } from "../../src/testing/fake-gateway.js";
type FakeTurnList = FakeTurn[];
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { composerAction } from "./crew-chat-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

const CHAT = ["experiential-large", "experiential-small"];
/** What `GET /v1/models` lists: chat models plus the gateway's Deepgram audio models. */
const MODELS = [...CHAT, "aura-2", "nova-3", "gpt-image-2", "flux-pro"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
/** The listing with modalities the bots' media tools choose from. */
const LISTING = { data: [
  ...CHAT.map((id) => ({ id, architecture: { input_modalities: ["text"], output_modalities: ["text"] } })),
  { id: "aura-2", architecture: { input_modalities: ["text"], output_modalities: ["audio"] } },
  { id: "nova-3", architecture: { input_modalities: ["audio"], output_modalities: ["text"] } },
  { id: "gpt-image-2", architecture: { input_modalities: ["text"], output_modalities: ["image"] } },
  { id: "flux-pro", architecture: { input_modalities: ["text"], output_modalities: ["image"] } },
] };

/** 16-bit mono WAV: `tone` seconds of a 220 Hz tone, then `quiet` seconds of silence. */
function wav(tone: number, quiet: number, rate = 16_000): Buffer {
  const count = Math.round((tone + quiet) * rate);
  const out = Buffer.alloc(44 + count * 2);
  out.write("RIFF", 0); out.writeUInt32LE(36 + count * 2, 4); out.write("WAVE", 8); out.write("fmt ", 12);
  out.writeUInt32LE(16, 16); out.writeUInt16LE(1, 20); out.writeUInt16LE(1, 22); out.writeUInt32LE(rate, 24); out.writeUInt32LE(rate * 2, 28);
  out.writeUInt16LE(2, 32); out.writeUInt16LE(16, 34); out.write("data", 36); out.writeUInt32LE(count * 2, 40);
  for (let index = 0; index < count; index += 1) out.writeInt16LE(index < tone * rate ? Math.round(Math.sin(2 * Math.PI * 220 * index / rate) * 9_000) : 0, 44 + index * 2);
  return out;
}

/** A solid PNG of `size` pixels square. */
function png(size: number, rgb: [number, number, number]): Buffer {
  const crcTable = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
  const crc = (bytes: Buffer) => { let c = 0xffffffff; for (const byte of bytes) c = crcTable[(c ^ byte) & 0xff]! ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
  const chunk = (type: string, data: Buffer) => { const head = Buffer.alloc(8); head.writeUInt32BE(data.length, 0); head.write(type, 4); const tail = Buffer.alloc(4); tail.writeUInt32BE(crc(Buffer.concat([head.subarray(4), data])), 0); return Buffer.concat([head, data, tail]); };
  const header = Buffer.alloc(13); header.writeUInt32BE(size, 0); header.writeUInt32BE(size, 4); header[8] = 8; header[9] = 2;
  const rows = Buffer.concat(Array.from({ length: size }, () => Buffer.from([0, ...Array.from({ length: size }, () => rgb).flat()])));
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", header), chunk("IDAT", deflateSync(rows)), chunk("IEND", Buffer.alloc(0))]);
}

const SPEECH = wav(0.4, 0);
function serveMedia(gateway: FakeGateway, transcript: () => string) {
  gateway.setModels(MODELS);
  gateway.setRead("/api/v1/models", LISTING);
  gateway.onPost((request: RecordedRequest) => {
    if (request.path === "/v1/audio/speech") return { status: 200, raw: SPEECH, contentType: "audio/wav" };
    if (request.path === "/v1/audio/transcriptions") return { status: 200, body: { text: transcript() } };
    if (request.path === "/v1/images/generations") return { status: 200, body: { created: 0, data: [{ b64_json: png(96, [40, 120, 200]).toString("base64") }] } };
    return { status: 200, body: {} };
  });
}
const bodies = (gateway: FakeGateway, path: string) => gateway.requests.filter((entry) => entry.path === path).map((entry) => entry.body as Record<string, unknown>);

async function launchCrew(root: string, gateway: FakeGateway, audio: string): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  // Chromium hears a recorded clip instead of a microphone.
  const fake = ["--use-mock-keychain", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", `--use-file-for-fake-audio-capture=${audio}`];
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: fake } : { args: [resolve("."), ...fake] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
  await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
  return { app, page };
}

/**
 * Feeds the app's microphone from a recorded clip. Chromium's own fake capture device needs a
 * session that may record audio (it hangs on a headless Mac), so the page's getUserMedia is
 * replaced with a stream played from the same clip; the app's permission and recording code runs
 * unchanged from there.
 */
async function feedMicrophone(page: Page, clip: Buffer) {
  await page.evaluate(async (base64) => {
    const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
    navigator.mediaDevices.getUserMedia = async () => {
      const context = new AudioContext();
      await context.resume();
      const source = context.createBufferSource();
      source.buffer = await context.decodeAudioData(bytes.slice().buffer);
      source.loop = true;
      const destination = context.createMediaStreamDestination();
      source.connect(destination);
      source.start();
      return destination.stream;
    };
  }, clip.toString("base64"));
}

async function allowIfAsked(page: Page) {
  const review = page.getByRole("region", { name: "Tool approval" });
  if (await review.isVisible().catch(() => false)) await review.getByRole("button", { name: "Allow for this chat" }).click();
}

test("Crew voice and media: image card and viewer on the bot's model, read aloud in its voice, a generated avatar", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-voice-"));
  const audio = join(root, "quiet.wav");
  await writeFile(audio, wav(0, 2));
  const gateway = await startFakeGateway([], MODELS);
  serveMedia(gateway, () => "");
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));

    // Nova's Voice tab: its own voice and its own image model.
    await openBotSettings(page, "Voice");
    const tab = page.locator(".crew-voice-tab");
    await tab.getByRole("button", { name: /^Nova's voice: / }).click();
    await page.getByRole("searchbox", { name: "Search voices for Nova" }).fill("luna");
    await page.getByRole("listbox", { name: "Nova's voice" }).getByRole("button", { name: "Luna", exact: true }).click();
    await expect(tab.getByRole("button", { name: "Nova's voice: Luna" })).toBeVisible();
    // Its media models sit on Abilities, beside what else it can use.
    await openBotSettings(page, "Media");
    await tab.getByRole("button", { name: /^Image model for this bot: / }).click();
    await page.getByRole("menu", { name: "Image model for this bot" }).getByRole("menuitemcheckbox", { name: "flux-pro" }).click();
    await expect.poll(() => page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")?.extensions.voice)).toMatchObject({ voice: "luna", imageModel: "flux-pro" });
    await page.screenshot({ path: testInfo.outputPath("voice-tab-light.png") });

    // A generated avatar becomes Nova's picture everywhere; the picture is edited only from Profile's avatar.
    await openBotSettings(page, "Identity");
    await page.locator("aside.crew-settings").getByRole("button", { name: "Change avatar" }).click();
    const picker = page.getByRole("dialog", { name: "Avatar" });
    await picker.getByRole("textbox", { name: "Direction for the picture" }).fill("a calm fox in a blue scarf");
    await picker.getByRole("button", { name: "Generate avatar" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await expect(sidebar.getByRole("button", { name: "Nova", exact: true }).locator("img")).toBeVisible({ timeout: 20_000 });
    const avatarRequest = bodies(gateway, "/v1/images/generations").at(-1)!;
    expect(avatarRequest.model).toBe("flux-pro");
    expect(String(avatarRequest.prompt)).toContain("a calm fox in a blue scarf");

    // generate_image: an image card inline, made on Nova's media model.
    gateway.script([{ calls: [{ name: "generate_image", arguments: { prompt: "A lighthouse at dawn, watercolor" } }] }, { text: "Here is the **lighthouse**. It sits on a cliff at dawn." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Draw a lighthouse");
    await input.press("Enter");
    const card = page.getByRole("figure", { name: /Generated image/ });
    await expect.poll(async () => { await allowIfAsked(page); return card.count(); }, { timeout: 30_000 }).toBe(1);
    await expect(card.locator("img")).toBeVisible();
    await expect(page.getByText("It sits on a cliff at dawn.")).toBeVisible({ timeout: 30_000 });
    const imageRequest = bodies(gateway, "/v1/images/generations").at(-1)!;
    expect(imageRequest.model).toBe("flux-pro");
    expect(imageRequest.prompt).toBe("A lighthouse at dawn, watercolor");
    await page.screenshot({ path: testInfo.outputPath("image-card-light.png") });

    // Open shows the viewer; Save writes the file.
    await card.getByRole("button", { name: /^Open / }).first().click();
    // The viewer's title is the prompt, never the file name.
    const viewer = page.getByRole("dialog", { name: "A lighthouse at dawn, watercolor" });
    await expect(viewer.locator("img")).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("viewer-light.png") });
    const target = join(root, "saved.png");
    await app.evaluate(({ dialog }, path) => { dialog.showSaveDialog = (async () => ({ canceled: false, filePath: path })) as typeof dialog.showSaveDialog; }, target);
    await viewer.getByRole("button", { name: "Download" }).click();
    await expect(viewer.getByText("Downloaded")).toBeVisible();
    expect((await stat(target)).size).toBeGreaterThan(100);
    // Show beside the chat: the picture moves into a pane next to the conversation, zooms there, and goes back to the full view.
    await viewer.getByRole("button", { name: "Show beside the chat" }).click();
    await expect(viewer).toHaveCount(0);
    const pane = page.getByRole("complementary").filter({ has: page.getByRole("button", { name: "Close preview" }) });
    await expect(pane.locator("img")).toBeVisible();
    await expect(pane.getByRole("separator", { name: "Resize panel" })).toBeVisible();
    await pane.locator("img").dblclick();
    await expect(pane.getByRole("button", { name: "Zoom 200%: back to fit" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("media-beside-light.png") });
    await pane.getByRole("button", { name: "Full view" }).click();
    await expect(viewer.locator("img")).toBeVisible();
    await expect(pane).toHaveCount(0);
    await page.keyboard.press("Escape");
    await expect(viewer).toHaveCount(0);

    // Read aloud: the reply in Nova's voice through /v1/audio/speech, played from the response.
    await page.locator(".crew-msg-bot").last().hover();
    await page.locator(".crew-msg-bot").last().getByRole("button", { name: "More actions" }).click();
    await page.getByRole("menuitem", { name: "Read this aloud" }).click();
    await expect.poll(() => bodies(gateway, "/v1/audio/speech").length, { timeout: 15_000 }).toBeGreaterThan(0);
    const speech = bodies(gateway, "/v1/audio/speech")[0]!;
    expect(speech).toMatchObject({ model: "aura-2", voice: "luna", response_format: "mp3" });
    expect(String(speech.input)).toBe("Here is the lighthouse. It sits on a cliff at dawn.");
    await expect.poll(() => page.evaluate(() => document.querySelector<HTMLAudioElement>("audio[data-crew-speaker]")?.src ?? "")).toMatch(/^blob:/);
    for (const request of gateway.requests.filter((entry) => entry.path.startsWith("/v1/audio") || entry.path.startsWith("/v1/images"))) {
      expect(request.headers.authorization).toBe("Bearer xpl_crew_test_only");
    }

    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("image-card-dark.png") });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew voice: dictation fills the message box, and a take-turns call sends the words and speaks the reply", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-voice-"));
  const audio = join(root, "speech.wav");
  // About a second of "speech", then a pause longer than the call's turn pause.
  const clip = wav(1, 3);
  await writeFile(audio, clip);
  const gateway = await startFakeGateway([], MODELS);
  let said = "Summarize the release notes";
  serveMedia(gateway, () => said);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const input = page.getByRole("textbox", { name: "Message" });
    await feedMicrophone(page, clip);

    // Dictation with the keys: Cmd+D (Ctrl+D) starts, the same keys stop, and the transcript lands in the draft.
    await input.click();
    await page.keyboard.press("ControlOrMeta+d");
    await expect(page.getByRole("button", { name: "Stop dictation" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("dictation-light.png") });
    await page.waitForTimeout(1_500);
    await page.keyboard.press("ControlOrMeta+d");
    await expect(page.getByRole("button", { name: "Stop dictation" })).toHaveCount(0, { timeout: 15_000 });
    await expect(input).toHaveValue("Summarize the release notes", { timeout: 15_000 });
    const upload = gateway.requests.find((entry) => entry.path === "/v1/audio/transcriptions")!;
    expect(String(upload.body)).toContain('name="model"\r\n\r\nnova-3');
    expect(String(upload.body)).toContain("audio/wav");
    await input.fill("");
    // The "+" menu's Start dictation and the stop button do the same.
    await composerAction(page, "Start dictation");
    await expect(page.getByRole("button", { name: "Stop dictation" })).toBeVisible();
    await page.waitForTimeout(1_200);
    await page.getByRole("button", { name: "Stop dictation" }).click();
    await expect(input).toHaveValue("Summarize the release notes", { timeout: 15_000 });
    await input.fill("");

    // A refused microphone is one toast, which its Dismiss closes; the next recording works again.
    await page.evaluate(() => {
      const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      (window as unknown as { __realMicrophone: typeof real }).__realMicrophone = real;
      navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("denied", "NotAllowedError"); };
    });
    await page.keyboard.press("ControlOrMeta+d");
    const refused = page.locator(".ui-toast").filter({ hasText: /The microphone couldn't start|needs Microphone access/ });
    await expect(refused).toHaveCount(1, { timeout: 10_000 });
    await expect(page.getByRole("button", { name: "Stop dictation" })).toHaveCount(0);
    await refused.getByRole("button", { name: "Dismiss" }).click();
    await expect(refused).toHaveCount(0);
    await page.evaluate(() => { navigator.mediaDevices.getUserMedia = (window as unknown as { __realMicrophone: typeof navigator.mediaDevices.getUserMedia }).__realMicrophone; });

    // A call: the heard turn is sent as the message, and the reply is spoken.
    said = "What should I work on today";
    gateway.script([{ text: "Start with the launch checklist." }]);
    await page.getByRole("button", { name: "Call Nova" }).click();
    const bar = page.getByRole("region", { name: "Call with Nova" });
    await expect(bar).toBeVisible();
    // The sidebar row carries a call mark while the call lasts.
    const novaRow = page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: /^Nova(,|$)/ }).first();
    await expect(novaRow.getByLabel("On a call")).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("call-bar-light.png") });
    await expect(page.locator(".crew-msg-user .crew-bubble", { hasText: "What should I work on today" })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("rich-markdown").getByText("Start with the launch checklist.")).toBeVisible({ timeout: 30_000 });
    await expect.poll(() => bodies(gateway, "/v1/audio/speech").map((body) => body.input), { timeout: 20_000 }).toContain("Start with the launch checklist.");
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("call-bar-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });
    // Mute: the call stops hearing (the phase says so) until Unmute.
    await bar.getByRole("button", { name: "Mute", exact: true }).click();
    await expect(bar.getByRole("button", { name: "Unmute", exact: true })).toHaveAttribute("aria-pressed", "true");
    await expect(bar).toContainText("Muted");
    const heardBefore = gateway.requests.filter((entry) => entry.path === "/v1/audio/transcriptions").length;
    await page.waitForTimeout(5_000);
    expect(gateway.requests.filter((entry) => entry.path === "/v1/audio/transcriptions").length).toBe(heardBefore);
    await bar.getByRole("button", { name: "Unmute", exact: true }).click();
    await expect(bar.getByRole("button", { name: "Mute", exact: true })).not.toHaveAttribute("aria-pressed", "true");
    await expect(bar).not.toContainText("Muted");
    await bar.getByRole("button", { name: "Hang up on Nova" }).click();
    await expect(novaRow.getByLabel("On a call")).toHaveCount(0);
    await expect(bar).toHaveCount(0);

    // The call leaves one row under its reply, with its length; it opens the record.
    const row = page.getByRole("button", { name: /^Call with Nova, \d+:\d\d$/ });
    await expect(row).toBeVisible();
    await row.click();
    const sheet = page.getByRole("dialog", { name: "Call with Nova" });
    await expect(sheet).toContainText("What should I work on today");
    await page.screenshot({ path: testInfo.outputPath("call-sheet-light.png") });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew voice: a voice note card, and an approval answered aloud on a call", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-voice-"));
  const audio = join(root, "speech.wav");
  const clip = wav(1, 3);
  await writeFile(audio, clip);
  const gateway = await startFakeGateway([], MODELS);
  const heard = ["Write a notes file", "yes"];
  serveMedia(gateway, () => heard.shift() ?? "");
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const input = page.getByRole("textbox", { name: "Message" });

    // send_voice_note: spoken in Nova's voice and attached to the reply, its words as the transcript.
    gateway.script([{ calls: [{ name: "send_voice_note", arguments: { text: "The build is green and the docs are updated." } }] }, { text: "Done, I sent you a note." }]);
    await input.fill("Tell me how it went");
    await input.press("Enter");
    const note = page.getByRole("region", { name: "Voice note" });
    await expect(note).toBeVisible({ timeout: 30_000 });
    await expect(note.getByRole("button", { name: "Play voice note" })).toBeEnabled();
    await note.getByText("Transcript").click();
    await expect(note).toContainText("The build is green and the docs are updated.");
    expect(bodies(gateway, "/v1/audio/speech").at(-1)).toMatchObject({ model: "aura-2", voice: "thalia", input: "The build is green and the docs are updated." });
    expect(JSON.stringify(gateway.completions().at(-2)!.tools)).toContain("send_voice_note");
    await page.screenshot({ path: testInfo.outputPath("voice-note-light.png") });
    await expect(page.getByText("Done, I sent you a note.")).toBeVisible({ timeout: 30_000 });

    // On a call, the approval is read out and a spoken "yes" allows it once.
    await feedMicrophone(page, clip);
    gateway.script([{ calls: [{ name: "write", arguments: { path: "notes.md", content: "# Notes\n" } }] }, { text: "I wrote notes.md." }]);
    await page.getByRole("button", { name: "Call Nova" }).click();
    await expect.poll(() => bodies(gateway, "/v1/audio/speech").map((body) => String(body.input)), { timeout: 30_000 })
      .toContainEqual(expect.stringMatching(/^Nova asks to write file\. Say yes to allow it, or no to deny it\.$/i));
    await expect(page.getByTestId("rich-markdown").getByText("I wrote notes.md.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("region", { name: "Tool approval" })).toHaveCount(0);
    await page.getByRole("button", { name: "Hang up on Nova" }).first().click();
    await page.getByRole("button", { name: /^Call with Nova, / }).click();
    await expect(page.getByRole("dialog", { name: "Call with Nova" })).toContainText("Allowed: Write file");
    await page.screenshot({ path: testInfo.outputPath("call-sheet-approval-light.png") });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew media: working files, a widget, a clip with its cost and the first-clip note, a quote, real setting tests, a cropped avatar, call presence", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-voice-"));
  const audio = join(root, "speech.wav");
  const clip = wav(1, 3);
  await writeFile(audio, clip);
  const gateway = await startFakeGateway([], MODELS);
  serveMedia(gateway, () => "Testing one two three");
  gateway.setModels([...MODELS, { id: "veo-3", object: "model", created: 0, owned_by: "exp" }]);
  gateway.setRead("/api/v1/models", { data: [...LISTING.data, { id: "veo-3", architecture: { input_modalities: ["text"], output_modalities: ["video"] } }] });
  gateway.setRead("/api/models/veo-3/providers", { model_id: "m", slug: "veo-3", providers: [{ unit_prices: { kind: "video_second", rates: { "": 50_000_000 } } }] });
  const mp4 = Buffer.concat([Buffer.from([0, 0, 0, 24]), Buffer.from("ftypisom"), Buffer.alloc(64)]);
  const job = { id: "video_0123abcd", object: "video", status: "completed", progress: 100, error: null };
  const media = (request: RecordedRequest): PostAnswer | null => {
    if (request.path === "/v1/videos" && request.method === "POST") return { status: 200, body: job };
    if (request.path === `/v1/videos/${job.id}/content`) return { status: 200, raw: mp4, contentType: "video/mp4" };
    if (request.path === `/v1/videos/${job.id}` || request.path === "/v1/videos") return { status: 200, body: request.path === "/v1/videos" ? { object: "list", data: [] } : job };
    return null;
  };
  gateway.onPost((request) => media(request) ?? (request.path === "/v1/audio/speech" ? { status: 200, raw: SPEECH, contentType: "audio/wav" }
    : request.path === "/v1/audio/transcriptions" ? { status: 200, body: { text: "Testing one two three" } }
      : request.path.startsWith("/v1/images/") ? { status: 200, body: { created: 0, data: [{ b64_json: png(96, [200, 120, 40]).toString("base64") }] } } : { status: 200, body: {} }));
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const input = page.getByRole("textbox", { name: "Message" });
    const send = async (text: string, turns: FakeTurnList, done: string) => {
      gateway.script(turns);
      await input.fill(text);
      await input.press("Enter");
      await expect.poll(async () => { await allowIfAsked(page); return page.getByTestId("rich-markdown").getByText(done).count(); }, { timeout: 30_000 }).toBe(1);
    };

    // A working file shows small in the strip under the reply, not as a card.
    await send("Make a logo file", [{ calls: [{ name: "generate_image", arguments: { prompt: "A round logo", save_as: "art/logo.png", quality: "low" } }] }, { text: "Saved art/logo.png." }], "Saved art/logo.png.");
    const strip = page.getByRole("region", { name: "Working files" });
    await expect(strip).toContainText("1 working file");
    await expect(strip.getByRole("button", { name: "Open logo.png" })).toBeVisible();
    expect(bodies(gateway, "/v1/images/generations").at(-1)).toMatchObject({ quality: "low" });

    // A widget runs in its sandbox.
    await send("Show a counter", [{ calls: [{ name: "show_widget", arguments: { title: "Counter", html: "<p id='v'>Count 0</p><script>document.getElementById('v').textContent = 'Count ' + (1 + 2);</script>" } }] }, { text: "There is your counter." }], "There is your counter.");
    await expect(page.frameLocator("iframe[title=Counter]").getByText("Count 3")).toBeVisible();

    // A quote makes nothing; a clip shows its estimated cost and, once, what clips cost.
    await send("How much is a clip?", [{ calls: [{ name: "generate_video", arguments: { prompt: "Waves at dusk", quote: true } }] }, { text: "That is the price." }], "That is the price.");
    await expect(page.getByText("About 20 credits for a 4 s 1280×720 clip on veo-3.")).toBeVisible();
    expect(gateway.requests.filter((entry) => entry.path === "/v1/videos" && entry.method === "POST")).toHaveLength(0);
    await send("Make the clip", [{ calls: [{ name: "generate_video", arguments: { prompt: "Waves at dusk" } }] }, { text: "Here is the clip." }], "Here is the clip.");
    const card = page.getByRole("figure", { name: /Generated clip/ });
    await expect(card).toContainText("about 20 credits");
    await expect(card.getByText("about 20 credits")).toHaveAttribute("title", /Bots stop at 2,000 credits of clips a day/);
    // The first clip any bot makes carries the one note on what clips cost; the quote above did not count.
    const firstClip = page.getByText(/^Clips cost credits\. Bots stop at 2,000 credits of clips a day/);
    await expect(card.getByText(/^Clips cost credits\. Bots stop at 2,000 credits of clips a day/)).toBeVisible({ timeout: 15_000 });
    await expect(firstClip).toHaveCount(1);
    // A clip is read only on request.
    await card.getByRole("button", { name: "Load video" }).click();
    await expect(card.getByRole("button", { name: "Load video" })).toHaveCount(0);
    await expect.poll(() => page.evaluate(async () => (await window.desktop.crew.invoke("voice", "clipSpend") as { usd: number }).usd)).toBeCloseTo(0.2);
    await page.screenshot({ path: testInfo.outputPath("clip-and-widget-light.png") });

    // The settings' tests make real short calls through the gateway.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: "Voice and media" }).click();
    const speechBefore = bodies(gateway, "/v1/audio/speech").length;
    // Voice and media is one page: the speech test, then the picture and clip tests.
    const tests = page.getByRole("button", { name: "Test" });
    await tests.nth(0).click();
    await expect(page.getByText('Works. Heard: "Testing one two three"')).toBeVisible();
    expect(bodies(gateway, "/v1/audio/speech").length).toBe(speechBefore + 1);
    await tests.nth(1).click();
    await expect(page.getByText("Works with gpt-image-2", { exact: true })).toBeVisible();
    await tests.nth(2).click();
    await expect(page.getByText("Works with veo-3. No clip was made.")).toBeVisible();
    await page.keyboard.press("Escape");

    // An uploaded picture is cropped to a circle and drawn everywhere.
    await openBotSettings(page, "Identity");
    await page.locator("aside.crew-settings").getByRole("button", { name: "Change avatar" }).click();
    const chooser = page.waitForEvent("filechooser");
    await page.getByRole("dialog", { name: "Avatar" }).getByRole("button", { name: "Upload picture", exact: true }).click();
    await (await chooser).setFiles({ name: "me.png", mimeType: "image/png", buffer: png(200, [30, 160, 90]) });
    const crop = page.getByRole("dialog", { name: "Crop the picture" });
    await crop.getByRole("slider", { name: "Zoom" }).fill("2");
    await page.screenshot({ path: testInfo.outputPath("avatar-crop-light.png") });
    await crop.getByRole("button", { name: "Use picture" }).click();
    await expect(crop).toHaveCount(0);
    await expect(page.getByRole("navigation", { name: "Crew" }).locator(".crew-avatar img").first()).toBeVisible();

    // In the call's own chat the call strip is the one place a call shows; the header's phone is not pressed.
    await feedMicrophone(page, clip);
    gateway.script([{ text: "Hello from the call." }]);
    await page.getByRole("button", { name: "Call Nova" }).click();
    const callStrip = page.getByRole("region", { name: "Call with Nova" });
    const presence = page.getByRole("region", { name: "On a call" });
    await expect(callStrip).toBeVisible();
    await expect(presence).toHaveCount(0);
    await expect(page.locator("main header").getByRole("button", { name: "On call", exact: true })).not.toHaveAttribute("aria-pressed", "true");
    await expect.poll(() => bodies(gateway, "/v1/audio/speech").map((body) => body.input), { timeout: 30_000 }).toContain("Hello from the call.");
    expect(await page.evaluate(() => (window as unknown as { __crewVoiceProbe: { between(a: string, b: string): number | null } }).__crewVoiceProbe.between("turn-ended", "sent"))).toBeGreaterThanOrEqual(0);
    // With a Workspace page over the chat, the sidebar shows it; its row only goes back to the call (hanging up is the call strip's job).
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Workspace", exact: true }).click();
    await expect(presence).toContainText("Nova");
    await expect(presence.getByRole("button", { name: "Hang up on Nova" })).toHaveCount(0);
    await presence.getByRole("button", { name: "Back to the call with Nova" }).click();
    await expect(presence).toHaveCount(0);
    await callStrip.getByRole("button", { name: "Hang up on Nova" }).click();
    await expect(callStrip).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew voice: a call in a channel thread talks in that thread", async ({}, testInfo) => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-voice-thread-"));
  const audio = join(root, "speech.wav");
  const clip = wav(1, 3);
  await writeFile(audio, clip);
  const gateway = await startFakeGateway([], MODELS);
  let said = "";
  serveMedia(gateway, () => said);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.evaluate(() => window.desktop.crew.invoke("rooms", "setRouting", { enabled: false }));
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true }).click();
    await feedMicrophone(page, clip);

    // A thread from the feed: opening it makes it the window's conversation, so the header calls it.
    await page.getByRole("button", { name: "Threads", exact: true }).click();
    gateway.script([{ text: "Thread is open." }]);
    const start = page.getByRole("textbox", { name: "Start a thread" });
    await start.fill("Plan the launch page");
    await start.press("Enter");
    const panel = page.getByRole("region", { name: /^Thread: / });
    await expect(panel.getByText("Thread is open.")).toBeVisible({ timeout: 30_000 });
    await expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 30_000 }).toBe(0);

    said = "What comes after the launch page";
    gateway.script([{ text: "The pricing page comes next." }]);
    // A channel's call is in its chat menu; the header keeps faces, Threads and the panel toggle.
    await expect(page.getByRole("button", { name: "Call Launch team" })).toHaveCount(0);
    await page.getByRole("button", { name: "Launch team menu", exact: true }).click();
    await page.getByRole("menuitem", { name: "Call Launch team" }).click();
    const bar = panel.getByRole("region", { name: "Call with Launch team" });
    await expect(bar).toBeVisible();
    await expect(panel.locator(".crew-msg-user .crew-bubble", { hasText: said })).toBeVisible({ timeout: 30_000 });
    await expect(panel.getByTestId("rich-markdown").getByText("The pricing page comes next.")).toBeVisible({ timeout: 30_000 });
    await page.screenshot({ path: testInfo.outputPath("call-thread-light.png") });
    await bar.getByRole("button", { name: "Hang up on Launch team" }).click();
    await expect(bar).toHaveCount(0);
    // The words went to the thread, not to the channel's main conversation.
    const main = await page.evaluate(async () => {
      const channel = (await window.desktop.crew.roster()).channels.find((entry) => entry.name === "Launch team")!;
      return JSON.stringify(await window.desktop.history(channel.conversationId));
    });
    expect(main).not.toContain(said);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew voice: with No default voice, a bot without its own voice asks for one to call, to read aloud, and a channel call names its silent members", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-voice-"));
  const audio = join(root, "quiet.wav");
  await writeFile(audio, wav(0, 2));
  const gateway = await startFakeGateway([], MODELS);
  serveMedia(gateway, () => "");
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));

    // Settings > Voice and media > Default voice: No default voice.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
    await dialog.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: "Voice and media" }).click();
    await dialog.getByRole("button", { name: /^Voice: / }).click();
    await page.getByRole("listbox", { name: "Voice" }).getByRole("button", { name: "No default voice", exact: true }).click();
    await expect(dialog.getByRole("button", { name: "Voice: No default voice" })).toBeVisible();
    await expect.poll(() => page.evaluate(async () => (await window.desktop.crew.invoke("voice", "settings") as { defaultVoice: string | null }).defaultVoice)).toBeNull();
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);

    // Read this aloud on Nova's reply points to where a voice is picked.
    gateway.script([{ text: "A reply to read." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("hi");
    await input.press("Enter");
    const reply = page.locator(".crew-msg-bot").last();
    await expect(reply).toContainText("A reply to read.", { timeout: 30_000 });
    await reply.hover();
    await reply.getByRole("button", { name: "More actions" }).click();
    await page.getByRole("menuitem", { name: "Read this aloud" }).click();
    await expect(page.getByText(/^Pick a voice/)).toBeVisible();
    expect(bodies(gateway, "/v1/audio/speech")).toHaveLength(0);

    // Calling Nova asks for a voice first.
    await page.getByRole("button", { name: "Call Nova" }).click();
    const setup = page.getByRole("dialog", { name: "Give Nova a voice" });
    await expect(setup).toBeVisible();
    await setup.getByRole("button", { name: "Close voice set-up" }).click();
    await expect(setup).toHaveCount(0);
    await expect(page.getByRole("region", { name: "Call with Nova" })).toHaveCount(0);

    // A channel call needs every member to have a voice.
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true }).click();
    await page.getByRole("button", { name: "Launch team menu", exact: true }).click();
    await page.getByRole("menuitem", { name: "Call Launch team" }).click();
    await expect(page.getByText("Give every channel member a voice before starting a channel call.")).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew media: a generated GIF offers no Copy image (the clipboard takes stills); a still picture keeps it", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-voice-"));
  const audio = join(root, "quiet.wav");
  await writeFile(audio, wav(0, 2));
  const gateway = await startFakeGateway([], MODELS);
  serveMedia(gateway, () => "");
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, audio);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const input = page.getByRole("textbox", { name: "Message" });
    const ask = async (text: string, turns: FakeTurnList, done: string) => {
      gateway.script(turns);
      await input.fill(text);
      await input.press("Enter");
      await expect.poll(async () => { await allowIfAsked(page); return page.getByTestId("rich-markdown").getByText(done).count(); }, { timeout: 30_000 }).toBe(1);
    };
    await ask("Draw a hand", [{ calls: [{ name: "generate_image", arguments: { prompt: "a hand" } }] }, { text: "Drawn." }], "Drawn.");
    await ask("Animate it", [{ calls: [{ name: "generate_image", arguments: { prompt: "a waving hand", format: "gif", frames: 4 } }] }, { text: "Animated." }], "Animated.");
    const cards = page.getByRole("figure", { name: /^Generated image/ });
    await expect(cards).toHaveCount(2);
    const still = cards.first(), gif = cards.last();
    await expect(gif).toContainText("4 frames");

    // The card's More menu.
    await gif.hover();
    await gif.getByRole("button", { name: "More" }).click();
    await expect(page.getByRole("menuitem", { name: "Download" })).toBeVisible();
    await expect(page.getByRole("menuitem", { name: "Copy image" })).toHaveCount(0);
    await page.keyboard.press("Escape");
    await still.hover();
    await still.getByRole("button", { name: "More" }).click();
    await expect(page.getByRole("menuitem", { name: "Copy image" })).toBeVisible();
    await page.keyboard.press("Escape");

    // The full view: the still has Copy image, the GIF beside it does not.
    await still.getByRole("button", { name: /^Open / }).click();
    const viewer = page.locator("dialog.ui-media");
    await expect(viewer.getByRole("button", { name: "Copy image" })).toBeVisible();
    await viewer.getByRole("button", { name: "Next" }).click();
    await expect(viewer.locator(".ui-media-count")).toHaveText(/^2 of 2$/);
    await expect(viewer.getByRole("button", { name: "Copy image" })).toHaveCount(0);
    await page.keyboard.press("Escape");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
