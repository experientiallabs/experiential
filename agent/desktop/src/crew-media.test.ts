import { parseMediaListing } from "../../src/media/catalog.js";
import { recordedCatalog } from "../../src/testing/fake-catalog.js";
import { describe, expect, it } from "vitest";
import {
  audioKind, audioModels, speechVoices, checkedBotVoice, checkedSettings, DEFAULT_MEDIA_SETTINGS, effectiveVoice, hangUpPhrase, redactSecrets, speakable, spokenDecision,
  utterances, VOICE_OPTIONS, WIDGET_HEIGHT_FIELD, WIDGET_MAX_HEIGHT, WIDGET_MIN_HEIGHT, widgetHeight,
} from "./crew-media.js";

describe("Crew voice vocabulary", () => {
  it("lists the gateway's 92 Aura voices, each name once", () => {
    expect(VOICE_OPTIONS).toHaveLength(92);
    expect(new Set(VOICE_OPTIONS.map((voice) => voice.id)).size).toBe(92);
    expect(VOICE_OPTIONS.find((voice) => voice.id === "celeste")).toEqual({ id: "celeste", label: "Celeste", language: "es" });
  });

  it("classifies audio models by modality, else by the gateway's real names, never taking Amazon's Nova chat models", () => {
    expect(audioKind("deepgram-aura-2")).toBe("speech");
    expect(audioKind("deepgram-nova-3")).toBe("transcription");
    expect(audioKind("deepgram/nova-3")).toBe("transcription");
    expect(audioKind("nova-2-lite-v1")).toBeNull();
    expect(audioKind("amazon.nova-2-lite-v1:0")).toBeNull();
    expect(audioKind("gpt-4o-mini-tts")).toBe("speech");
    expect(audioKind("whisper-1")).toBe("transcription");
    // Declared modalities win over the name.
    expect(audioKind({ id: "nova-2-lite-v1", input: ["text", "image"], output: ["text"] })).toBeNull();
    expect(audioKind({ id: "custom-voice", input: ["text"], output: ["audio"] })).toBe("speech");
    expect(audioKind({ id: "nova-2-multimodal-embeddings", input: ["text", "image", "audio", "video"], output: ["text"] })).toBeNull();
  });

  it("offers speech only on models whose voices it has, so a voice always matches its model's provider", () => {
    expect(speechVoices("deepgram-aura-2")).toBe(VOICE_OPTIONS);
    expect(speechVoices({ id: "deepgram-aura-2", vendor: "deepgram" })).toBe(VOICE_OPTIONS);
    expect(speechVoices("eleven_flash_v2_5")).toEqual([]);
    expect(speechVoices("tts-1")).toEqual([]);
    expect(audioModels(["eleven_flash_v2_5", "tts-1", "nova-2-lite-v1", "deepgram-nova-2", "deepgram-aura-2", "whisper-1", "deepgram-nova-3", "experiential-large"]))
      .toEqual({ speech: ["deepgram-aura-2"], transcription: ["deepgram-nova-3", "deepgram-nova-2", "whisper-1"] });
  });

  it("classifies the recorded production listing: Deepgram's Aura speaks, Nova-3 hears, the Nova chat model is neither", () => {
    const listing = parseMediaListing(recordedCatalog().listing);
    expect(audioModels(listing)).toEqual({ speech: ["deepgram-aura-2"], transcription: ["deepgram-nova-3", "deepgram-nova-2", "gpt-4o-mini-transcribe", "whisper-1"] });
  });

  it("checks settings from disk and the renderer, keeping defaults for anything unknown", () => {
    expect(checkedSettings(undefined)).toEqual(DEFAULT_MEDIA_SETTINGS);
    expect(checkedSettings({ playbackRate: 3, turnPause: 2.5, defaultVoice: "nobody", language: "xx", imagesPerReply: 11, speechModel: "aura-2; rm" }))
      .toMatchObject({ playbackRate: 1, turnPause: 2.5, defaultVoice: "thalia", language: null, imagesPerReply: 4, speechModel: null });
    expect(checkedSettings({ defaultVoice: null }).defaultVoice).toBeNull();
    expect(checkedBotVoice({ voice: "luna", voiceNotes: false, everyReplyNote: true, playbackRate: 1.5 }))
      .toMatchObject({ voice: "luna", voiceNotes: false, everyReplyNote: true, playbackRate: 1.5, notifications: true });
  });

  it("lets a bot's own choices win, and no voice notes means no note with every reply", () => {
    const app = checkedSettings({ everyReplyNote: true, playbackRate: 1.25, imageModel: "gpt-image-2" });
    expect(effectiveVoice(checkedBotVoice({}), app)).toMatchObject({ voice: "thalia", ownVoice: false, playbackRate: 1.25, everyReplyNote: true, imageModel: "gpt-image-2" });
    expect(effectiveVoice(checkedBotVoice({ voice: "zeus", imageModel: "flux-pro", voiceNotes: false }), app))
      .toMatchObject({ voice: "zeus", ownVoice: true, everyReplyNote: false, imageModel: "flux-pro" });
  });

  it("turns markdown into words worth saying", () => {
    expect(speakable("# Plan\n\n- **Ship** the [docs](https://x.dev)\n\n```ts\nconst a = 1;\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nSee `README.md` at https://example.com"))
      .toBe("Plan Ship the docs There is a code block in the chat. There is a table in the chat. See README.md at a link");
  });

  it("masks keys and tokens before text leaves for a voice", () => {
    expect(redactSecrets("key xpl_abcdefghijkl and sk-abcdefghijklmnopqrstu and ghp_abcdefghijklmnopqrstu and AKIAABCDEFGHIJKLMNOP"))
      .toBe("key a hidden key and a hidden key and a hidden key and a hidden key");
  });

  it("splits text into a short first utterance and capped ones after", () => {
    const parts = utterances("Hi there. This is the second sentence, which is a little longer than the first one. And a third.", 20, 60);
    expect(parts[0]).toBe("Hi there.");
    for (const part of parts) expect(part.length).toBeLessThanOrEqual(60);
    expect(parts.join(" ")).toBe("Hi there. This is the second sentence, which is a little longer than the first one. And a third.");
    expect(utterances("")).toEqual([]);
  });

  it("hears a clear yes or no to an approval, never filler or a long sentence", () => {
    expect(spokenDecision("Yes.")).toBe("yes");
    expect(spokenDecision("yes please go ahead")).toBe("yes");
    expect(spokenDecision("No, don't")).toBe("no");
    expect(spokenDecision("okay")).toBeNull();
    expect(spokenDecision("sure")).toBeNull();
    expect(spokenDecision("yes but actually no")).toBeNull();
    expect(spokenDecision("yes I think that you should probably go")).toBeNull();
    expect(hangUpPhrase("Hang up.")).toBe(true);
    expect(hangUpPhrase("end the call")).toBe(true);
    expect(hangUpPhrase("don't hang up yet")).toBe(false);
  });
});

describe("widgetHeight", () => {
  const frame = { name: "frame" };
  const from = (data: unknown, source: unknown = frame) => widgetHeight({ source, data }, frame);
  it("takes the one numeric field from the card's own frame, rounded up and clamped", () => {
    expect(from({ [WIDGET_HEIGHT_FIELD]: 63.2 })).toBe(64);
    expect(from({ [WIDGET_HEIGHT_FIELD]: 3 })).toBe(WIDGET_MIN_HEIGHT);
    expect(from({ [WIDGET_HEIGHT_FIELD]: 5000 })).toBe(WIDGET_MAX_HEIGHT);
  });
  it("ignores another window, a missing frame, and any other shape", () => {
    expect(from({ [WIDGET_HEIGHT_FIELD]: 100 }, { name: "other" })).toBeNull();
    expect(widgetHeight({ source: null, data: { [WIDGET_HEIGHT_FIELD]: 100 } }, null)).toBeNull();
    expect(from({ [WIDGET_HEIGHT_FIELD]: 100, extra: 1 })).toBeNull();
    expect(from({ height: 100 })).toBeNull();
    expect(from({ [WIDGET_HEIGHT_FIELD]: "100" })).toBeNull();
    expect(from({ [WIDGET_HEIGHT_FIELD]: Number.NaN })).toBeNull();
    expect(from({ [WIDGET_HEIGHT_FIELD]: Number.POSITIVE_INFINITY })).toBeNull();
    expect(from([100])).toBeNull();
    expect(from("100")).toBeNull();
    expect(from(null)).toBeNull();
    expect(from(Object.assign(Object.create({ evil: true }), { [WIDGET_HEIGHT_FIELD]: 100 }))).toBeNull();
  });
});

it("keeps a chosen microphone's id and name, and drops a name without an id", () => {
  expect(checkedSettings({ microphone: "abc123==", microphoneLabel: "Desk microphone" })).toMatchObject({ microphone: "abc123==", microphoneLabel: "Desk microphone" });
  expect(checkedSettings({ microphone: "bad id with spaces", microphoneLabel: "x" })).toMatchObject({ microphone: null, microphoneLabel: null });
  expect(checkedSettings({ microphoneLabel: "Orphan" })).toMatchObject({ microphone: null, microphoneLabel: null });
});
