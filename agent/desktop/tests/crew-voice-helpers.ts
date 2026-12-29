import { _electron as electron, expect, type ElectronApplication, type Page } from "@playwright/test";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { deflateSync } from "node:zlib";
import { AUDIO_ROWS, catalogRow, type CatalogModelFields } from "../../src/testing/fake-catalog.js";
import type { FakeGateway, RecordedRequest } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

export const CHAT = ["experiential-large", "experiential-small"];
/** The catalog behind the listings, in production's shape and ids: chat models, Deepgram's audio models, image models. */
export const CATALOG: CatalogModelFields[] = [
  ...CHAT.map((slug) => ({ slug })),
  ...AUDIO_ROWS.filter((row) => row.slug.startsWith("deepgram-")),
  { slug: "gpt-image-2", input_modalities: ["text"], output_modalities: ["image"], supported_params: {} },
  { slug: "flux-pro", input_modalities: ["text"], output_modalities: ["image"], supported_params: {} },
];
/** What `GET /v1/models` lists: every catalog model by its slug. */
export const MODELS = CATALOG.map(({ slug }) => ({ id: slug, object: "model", created: 0, owned_by: "exp" }));
/** Rows for `gateway.setCatalog`, with any extra models. */
export const catalogRows = (extra: CatalogModelFields[] = []) => [...CATALOG, ...extra].map((fields) => catalogRow(fields));

/** 16-bit mono WAV: `tone` seconds of a 220 Hz tone, then `quiet` seconds of silence. */
export function wav(tone: number, quiet: number, rate = 16_000): Buffer {
  const count = Math.round((tone + quiet) * rate);
  const out = Buffer.alloc(44 + count * 2);
  out.write("RIFF", 0); out.writeUInt32LE(36 + count * 2, 4); out.write("WAVE", 8); out.write("fmt ", 12);
  out.writeUInt32LE(16, 16); out.writeUInt16LE(1, 20); out.writeUInt16LE(1, 22); out.writeUInt32LE(rate, 24); out.writeUInt32LE(rate * 2, 28);
  out.writeUInt16LE(2, 32); out.writeUInt16LE(16, 34); out.write("data", 36); out.writeUInt32LE(count * 2, 40);
  for (let index = 0; index < count; index += 1) out.writeInt16LE(index < tone * rate ? Math.round(Math.sin(2 * Math.PI * 220 * index / rate) * 9_000) : 0, 44 + index * 2);
  return out;
}

/** A solid PNG of `size` pixels square. */
export function png(size: number, rgb: [number, number, number]): Buffer {
  const crcTable = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
  const crc = (bytes: Buffer) => { let c = 0xffffffff; for (const byte of bytes) c = crcTable[(c ^ byte) & 0xff]! ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
  const chunk = (type: string, data: Buffer) => { const head = Buffer.alloc(8); head.writeUInt32BE(data.length, 0); head.write(type, 4); const tail = Buffer.alloc(4); tail.writeUInt32BE(crc(Buffer.concat([head.subarray(4), data])), 0); return Buffer.concat([head, data, tail]); };
  const header = Buffer.alloc(13); header.writeUInt32BE(size, 0); header.writeUInt32BE(size, 4); header[8] = 8; header[9] = 2;
  const rows = Buffer.concat(Array.from({ length: size }, () => Buffer.from([0, ...Array.from({ length: size }, () => rgb).flat()])));
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", header), chunk("IDAT", deflateSync(rows)), chunk("IEND", Buffer.alloc(0))]);
}

export const SPEECH = wav(0.4, 0);
export function serveMedia(gateway: FakeGateway, transcript: () => string) {
  gateway.setModels(MODELS);
  gateway.setCatalog(catalogRows());
  gateway.onPost((request: RecordedRequest) => {
    if (request.path === "/v1/audio/speech") return { status: 200, raw: SPEECH, contentType: "audio/wav" };
    if (request.path === "/v1/audio/transcriptions") return { status: 200, body: { text: transcript() } };
    if (request.path === "/v1/images/generations") return { status: 200, body: { created: 0, data: [{ b64_json: png(96, [40, 120, 200]).toString("base64") }] } };
    return { status: 200, body: {} };
  });
}
export const bodies = (gateway: FakeGateway, path: string) => gateway.requests.filter((entry) => entry.path === path).map((entry) => entry.body as Record<string, unknown>);

/** Launches Crew with a fake microphone; `fresh` makes the starter crew, otherwise the crew from the last launch opens. */
export async function launchCrew(root: string, gateway: FakeGateway, audio: string, fresh = true, env: Record<string, string> = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  // Chromium hears a recorded clip instead of a microphone.
  const fake = ["--use-mock-keychain", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", `--use-file-for-fake-audio-capture=${audio}`];
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: fake } : { args: [resolve("."), ...fake] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", ...env },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  if (fresh) {
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    await page.getByRole("button", { name: "Create this crew" }).click();
  }
  await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
  return { app, page };
}

/**
 * Feeds the app's microphone from a recorded clip. Chromium's own fake capture device needs a
 * session that may record audio (it hangs on a headless Mac), so the page's getUserMedia is
 * replaced with a stream played from the same clip; the app's permission and recording code runs
 * unchanged from there.
 */
export async function feedMicrophone(page: Page, clip: Buffer) {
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

export async function allowIfAsked(page: Page) {
  const review = page.getByRole("region", { name: "Tool approval" });
  if (await review.isVisible().catch(() => false)) await review.getByRole("button", { name: "Allow for this chat" }).click();
}

/** Records the audio constraints of every microphone request from now on (the fed clip still plays). */
export async function recordMicrophoneRequests(page: Page): Promise<() => Promise<unknown[]>> {
  await page.evaluate(() => {
    const asked: unknown[] = [];
    (window as unknown as { __micAsked: unknown[] }).__micAsked = asked;
    const fed = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = (constraints) => { asked.push(JSON.parse(JSON.stringify(constraints?.audio ?? null))); return fed(constraints); };
  });
  return () => page.evaluate(() => (window as unknown as { __micAsked: unknown[] }).__micAsked);
}

/** Opens app Settings at a section tab. */
export async function openAppSettings(app: ElectronApplication, page: Page, section: string) {
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
  const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
  await dialog.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: section }).click();
  return dialog;
}
