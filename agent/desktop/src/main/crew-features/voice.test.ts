import { mkdtemp, readFile, rm, writeFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { GatewayConfig } from "../../../../src/gateway/config.js";
import type { CrewBot, CrewRoster } from "../../shared.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "./types.js";
import { createVoiceFeature, VoiceHost } from "./voice.js";
import { unusedContext } from "./context.fixture.js";
import { textOf } from "./context.fixture.js";
import { AUDIO_ROWS, catalogListing, catalogRow } from "../../../../src/testing/fake-catalog.js";

vi.mock("electron", () => ({ BrowserWindow: { getFocusedWindow: () => null, getAllWindows: () => [] }, Notification: { isSupported: () => false }, clipboard: {}, ClipboardItem: class {}, dialog: {}, nativeImage: {} }));

const CATALOG = [catalogRow({ slug: "experiential-large" }), ...AUDIO_ROWS.map((row) => catalogRow(row)), catalogRow({ slug: "tts-1", input_modalities: ["text"], output_modalities: ["audio"], supported_params: {} }),
  catalogRow({ slug: "gpt-image-2", input_modalities: ["text"], output_modalities: ["image"], supported_params: {} })];
const WAV = (() => { const out = Buffer.alloc(48); out.write("RIFF", 0); out.write("WAVE", 8); return new Uint8Array(out); })();
const gateway: GatewayConfig = { kind: "hosted", baseUrl: "https://api.example/v1", apiKey: "xpl_test_key", headers: { "x-explabs-session-id": "s1", "x-explabs-tags": "crew" } } as GatewayConfig;

let root: string;
let roster: CrewRoster;
let requests: { url: string; method: string; body: unknown; headers: Record<string, string> }[];
const bot = (name: string, extensions: Record<string, unknown> = {}): CrewBot => ({
  id: `00000000-0000-4000-8000-00000000000${name.length}`, name, role: "", personality: "", model: "experiential-large", color: "green", avatar: { kind: "initial" },
  pinned: false, hidden: false, unread: false, conversationId: "11111111-1111-4111-8111-111111111111", extensions,
}) as CrewBot;

const fetchImpl = (async (url: string, init: RequestInit) => {
  const body = init.body instanceof FormData ? Object.fromEntries([...init.body.entries()].map(([key, value]) => [key, typeof value === "string" ? value : `file:${(value as File).type}`]))
    : init.body ? JSON.parse(String(init.body)) : undefined;
  requests.push({ url, method: init.method ?? "GET", body, headers: init.headers as Record<string, string> });
  // Production's listings: /v1/models by slug, /api/v1/models with modalities (fake-catalog.ts), Deepgram's real ids.
  if (url.endsWith("/api/v1/models")) return Response.json(catalogListing(CATALOG));
  if (url.endsWith("/v1/models")) return Response.json({ data: [...CATALOG.map(({ model }) => ({ id: model.slug })), { id: "seeing-1", supports_image_input: true }] });
  if (url.endsWith("/audio/speech")) return new Response(WAV, { headers: { "content-type": "audio/wav" } });
  if (url.endsWith("/audio/transcriptions")) return Response.json({ text: " hello there " });
  return new Response("not found", { status: 404 });
}) as unknown as typeof globalThis.fetch;

function context(): CrewFeatureContext {
  const dataDir = join(root, "voice");
  return {
    ...unusedContext(),
    id: "voice", dataDir,
    readJson: async (file, fallback) => { try { return JSON.parse(await readFile(join(dataDir, file), "utf8")); } catch { return fallback; } },
    writeJson: async (file, value) => { await mkdir(dataDir, { recursive: true }); await writeFile(join(dataDir, file), JSON.stringify(value)); },
    roster: () => roster,
    chatFor: (id) => roster.bots.find((entry) => entry.conversationId === id) ? { kind: "bot", id: roster.bots.find((entry) => entry.conversationId === id)!.id } : null,
    setExtension: async (chat, value) => { const found = roster.bots.find((entry) => entry.id === chat.id)!; found.extensions = { ...found.extensions, voice: value }; },
    emit: vi.fn(), send: vi.fn(),
    gateway: async () => gateway,
    workingDirectory: async () => join(root, "work"),
    history: async () => [],
  };
}
const planFor = (speaker: CrewBot): CrewRunPlan => ({ chat: { kind: "bot", id: speaker.id }, conversationId: speaker.conversationId, prompt: "hi", speaker, teammates: [] });

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-voice-"));
  await mkdir(join(root, "work"), { recursive: true });
  roster = { bots: [bot("Nova")], channels: [] };
  requests = [];
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

it("speaks through /v1/audio/speech in the bot's voice with the session key, secrets masked", async () => {
  const feature = createVoiceFeature(new VoiceHost(fetchImpl));
  const ctx = context();
  await feature.handlers!.saveBotVoice!(ctx, roster.bots[0]!.id, { voice: "luna", playbackRate: 1.5 });
  expect(roster.bots[0]!.extensions.voice).toMatchObject({ voice: "luna", playbackRate: 1.5 });
  const answer = await feature.handlers!.speak!(ctx, { text: "Your key is xpl_secretsecret123.", botId: roster.bots[0]!.id }) as { mimeType: string };
  expect(answer.mimeType).toBe("audio/wav");
  const speech = requests.find((entry) => entry.url.endsWith("/audio/speech"))!;
  expect(speech.body).toEqual({ model: "deepgram-aura-2", input: "Your key is a hidden key.", voice: "luna", response_format: "mp3" });
  expect(speech.headers.authorization).toBe("Bearer xpl_test_key");
  expect(speech.headers["x-explabs-tags"]).toBeUndefined();
  await expect(feature.handlers!.speak!(ctx, { text: "   " })).rejects.toThrow(/missing/);
});

it("transcribes a recording on Deepgram Nova-3 in the chosen language", async () => {
  const feature = createVoiceFeature(new VoiceHost(fetchImpl));
  const ctx = context();
  await feature.handlers!.saveSettings!(ctx, { language: "de" });
  expect(await feature.handlers!.transcribe!(ctx, WAV, "audio/wav")).toEqual({ text: "hello there" });
  expect(requests.find((entry) => entry.url.endsWith("/audio/transcriptions"))!.body).toEqual({ model: "deepgram-nova-3", file: "file:audio/wav", response_format: "json", language: "de" });
  await expect(feature.handlers!.transcribe!(ctx, WAV, "text/html")).rejects.toThrow(/WAV/);
});

it("offers send_voice_note only when voice notes are on, and saves the note with its words", async () => {
  const feature = createVoiceFeature(new VoiceHost(fetchImpl));
  const ctx = context();
  const nova = roster.bots[0]!;
  const tool = (feature.tools!(planFor(nova), ctx) as CrewTool[]).find((entry) => entry.name === "send_voice_note");
  const said = await tool!.run({ text: "All tests pass." }, { plan: planFor(nova), signal: new AbortController().signal });
  const id = /Voice note ([0-9a-f-]{36}) attached/.exec(textOf(said))![1]!;
  const note = await feature.handlers!.voiceNote!(ctx, id) as { note: { text: string }; mimeType: string };
  expect(note.note.text).toBe("All tests pass.");
  expect(note.mimeType).toBe("audio/wav");
  await expect(tool!.run({ text: "x".repeat(1_001) }, { plan: planFor(nova), signal: new AbortController().signal })).rejects.toThrow(/limited to 1000 characters; this one is 1001/);
  nova.extensions.voice = { voiceNotes: false };
  expect((feature.tools!(planFor(nova), ctx) as CrewTool[]).map((entry) => entry.name)).toEqual(["show_widget", "attach_file"]);
});

it("gives the runner the bot's media defaults and states the every-reply note in its instructions", async () => {
  const feature = createVoiceFeature(new VoiceHost(fetchImpl));
  const ctx = context();
  await feature.onReady!(ctx);
  await feature.handlers!.saveSettings!(ctx, { everyReplyNote: true, imagesPerReply: 2 });
  const nova = roster.bots[0]!;
  nova.extensions.voice = { voice: "zeus", imageModel: "flux-pro" };
  expect(await feature.media!(planFor(nova), ctx)).toEqual({ image: "flux-pro", speech: "deepgram-aura-2", transcription: "deepgram-nova-3", voice: "zeus", videoBudgetUsd: 20, imagesPerReply: 2, clipsPerReply: 12, speak: true });
  expect(await feature.media!({ ...planFor(nova), origin: "feature" }, ctx)).toMatchObject({ automated: true });
  const text = feature.instructions!(planFor(nova), ctx)!;
  expect(text).toContain("at most 2 images");
  expect(text).toContain("The app sends the user a spoken copy of each of your replies");
  nova.extensions.voice = { voice: "zeus", voiceNotes: false };
  expect(await feature.media!(planFor(nova), ctx)).toMatchObject({ speak: false });
});

it("holds pasted images for the next message, within the limits, and names them to the bot", async () => {
  const feature = createVoiceFeature(new VoiceHost(fetchImpl));
  const ctx = context();
  const nova = roster.bots[0]!;
  const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 0]);
  const path = await feature.handlers!.attachImage!(ctx, nova.conversationId, "Screen Shot.png", png) as string;
  expect(path).toMatch(/^attachments\/screen-shot-[0-9a-f]{6}\.png$/);
  expect(await feature.handlers!.attachedImages!(ctx, nova.conversationId)).toEqual([path]);
  expect(feature.instructions!(planFor(nova), ctx)).toContain(`the user attached: ${path}`);
  await expect(feature.handlers!.attachImage!(ctx, nova.conversationId, "x", new Uint8Array([1, 2, 3]))).rejects.toThrow(/Could not read that file/);
  await feature.onRunStart!({ chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, runId: "r" }, ctx);
  expect(await feature.handlers!.attachedImages!(ctx, nova.conversationId)).toEqual([]);
  expect(ctx.emit).toHaveBeenCalledWith("attachments", { conversationId: nova.conversationId });
});

it("keeps a record only for a call that sent something", async () => {
  const feature = createVoiceFeature(new VoiceHost(fetchImpl));
  const ctx = context();
  const conversationId = roster.bots[0]!.conversationId;
  const base = { id: "", conversationId, chatName: "Nova", startedAt: 1, endedAt: 65_001, requests: ["hi"], approvals: [{ tool: "Write file", outcome: "allowed" }] };
  await feature.handlers!.recordCall!(ctx, { ...base, runIds: [] });
  expect(await feature.handlers!.calls!(ctx, conversationId)).toEqual([]);
  await feature.handlers!.recordCall!(ctx, { ...base, runIds: ["run-1"] });
  expect(await feature.handlers!.calls!(ctx, conversationId)).toMatchObject([{ chatName: "Nova", runIds: ["run-1"], approvals: [{ tool: "Write file", outcome: "allowed" }] }]);
});

it("shows a picture of the bot's folder with attach_file, any other finished file as a card, and refuses folders and paths outside", async () => {
  const feature = createVoiceFeature(new VoiceHost(fetchImpl));
  const ctx = context();
  const nova = roster.bots[0]!;
  await writeFile(join(root, "work", "chart.png"), new Uint8Array([0x89, 0x50, 0x4e, 0x47]));
  await writeFile(join(root, "work", "notes.txt"), "hi");
  const tool = (feature.tools!(planFor(nova), ctx) as CrewTool[]).find((entry) => entry.name === "attach_file")!;
  const call = { plan: planFor(nova), signal: new AbortController().signal };
  expect(await tool.run({ path: "chart.png" }, call)).toBe("Showing chart.png in the chat.");
  expect(await tool.run({ path: "notes.txt" }, call)).toBe("Showing notes.txt as a file card in the chat.");
  await mkdir(join(root, "work", "out"), { recursive: true });
  await expect(tool.run({ path: "out" }, call)).rejects.toThrow(/regular file|that path is a folder/);
  await expect(tool.run({ path: "../secret.png" }, call)).rejects.toThrow(/inside this workspace|ENOENT/);
});

it("counts each clip's cost once against today's budget, and remembers the first clip", async () => {
  const feature = createVoiceFeature(new VoiceHost(fetchImpl));
  const ctx = context();
  const nova = roster.bots[0]!;
  const turn = { id: "run-1", index: 0, events: [
    { type: "tool_start", id: "t1", name: "generate_video", args: {}, seq: 1, ts: 1 },
    { type: "tool_end", id: "t1", name: "generate_video", isError: false, output: "", durationMs: 1, seq: 2, ts: 2, media: [{ kind: "video", path: "generated/a.mp4", mimeType: "video/mp4", bytes: 1, model: "veo", costUsd: 1.5, costEstimated: true }] },
  ] };
  ctx.history = async () => [turn] as never;
  await feature.handlers!.saveSettings!(ctx, { videoDailyCredits: 300 });
  await feature.onRunEnd!({ chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, runId: "run-1", status: "complete" }, ctx);
  await feature.onRunEnd!({ chat: { kind: "bot", id: nova.id }, conversationId: nova.conversationId, runId: "run-1", status: "complete" }, ctx);
  expect(await feature.handlers!.clipSpend!(ctx)).toMatchObject({ usd: 1.5, firstClip: { conversationId: nova.conversationId, runId: "run-1", toolId: "t1" } });
  expect((await feature.media!(planFor(nova), ctx))?.videoBudgetUsd).toBe(1.5);
});

it("keeps a widget's page for the chat to show in a sandbox", async () => {
  const feature = createVoiceFeature(new VoiceHost(fetchImpl));
  const ctx = context();
  const tool = (feature.tools!(planFor(roster.bots[0]!), ctx) as CrewTool[]).find((entry) => entry.name === "show_widget")!;
  const said = await tool.run({ title: "Timer", html: "<p>0:00</p>", height: 9_000 }, { plan: planFor(roster.bots[0]!), signal: new AbortController().signal });
  const id = /Widget ([0-9a-f-]{36}) shown/.exec(textOf(said))![1]!;
  expect(await feature.handlers!.widget!(ctx, id)).toMatchObject({ title: "Timer", height: 720, html: expect.stringMatching(/^<meta name="color-scheme"[^]*<p>0:00<\/p>$/) });
  await expect(tool.run({ title: "Big", html: "x".repeat(210 * 1024) }, { plan: planFor(roster.bots[0]!), signal: new AbortController().signal })).rejects.toThrow(/200 KB/);
});

it("sends a message with pictures to a model that sees them, and keeps stills of an attached clip with it", async () => {
  const feature = createVoiceFeature(new VoiceHost(fetchImpl));
  const ctx = context();
  const nova = roster.bots[0]!;
  expect(await feature.model!(planFor(nova), ctx)).toBeUndefined();
  const mp4 = new Uint8Array([0, 0, 0, 24, ...Buffer.from("ftypisom"), 0, 0, 0, 0]);
  const clip = await feature.handlers!.attachImage!(ctx, nova.conversationId, "Demo.mp4", mp4) as string;
  expect(clip).toMatch(/^attachments\/demo-[0-9a-f]{6}\.mp4$/);
  const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 0]);
  const stills = await feature.handlers!.attachFrames!(ctx, nova.conversationId, clip, [png, png]) as string[];
  expect(stills).toHaveLength(2);
  expect(await feature.handlers!.attachedImages!(ctx, nova.conversationId)).toEqual([clip]);
  expect(feature.instructions!(planFor(nova), ctx)).toContain(`${clip} (a clip; stills from it: ${stills.join(", ")})`);
  expect(await feature.model!(planFor(nova), ctx)).toBe("seeing-1");
  expect(ctx.emit).toHaveBeenCalledWith("picture-model", { conversationId: nova.conversationId, model: "seeing-1" });
  await feature.handlers!.detachImage!(ctx, nova.conversationId, clip);
  expect(await feature.handlers!.attachedImages!(ctx, nova.conversationId)).toEqual([]);
});

it("puts the window's theme first in a widget page, so the widget's own styles still win", async () => {
  const { themedWidget } = await import("./voice-media.js");
  expect(themedWidget("<!DOCTYPE html><html><head><title>x</title></head></html>")).toMatch(/^<!DOCTYPE html><html><head><meta name="color-scheme" content="light dark"><style>[^<]*<\/style><script>[^]*?<\/script><title>/);
  // The page reports its content height with the one field the window accepts, to its parent only.
  expect(themedWidget("<p>Hi</p>")).toContain('parent.postMessage({expCodeWidgetHeight:');
  expect(themedWidget("<!doctype html><p>Hi</p>")).toMatch(/^<!doctype html><meta name="color-scheme"/);
  expect(themedWidget("<p>Hi</p>")).toMatch(/^<meta name="color-scheme"[^]*<p>Hi<\/p>$/);
});
