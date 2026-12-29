import { describe, expect, it } from "vitest";
import type { GatewayConfig } from "../gateway/config.js";
import { MediaCatalog, mediaOrigin, parseMediaListing, parseVideoSecondRates, rankForKind, servesKind, videoSecondUsd } from "./catalog.js";

const hosted: GatewayConfig = { kind: "hosted", baseUrl: "https://api.example/v1", apiKey: "xpl_k" };

const entry = (id: string, input: string[], output: string[], slug = id) => ({ id, canonical_slug: slug, architecture: { input_modalities: input, output_modalities: output } });

export const LISTING = {
  data: [
    entry("claude-x", ["text", "image"], ["text"]),
    entry("gpt-image-1", ["text"], ["image"]),
    entry("gpt-image-2", ["text"], ["image"]),
    entry("gpt-image-2-flare", ["text"], ["image"]),
    entry("grok-imagine-image", ["text"], ["image"]),
    entry("stable-image-inpaint", ["text", "image"], ["image"]),
    entry("google/gemini-image", ["text", "image"], ["text", "image"], "gemini-image"),
    entry("deepgram/deepgram-aura-2", ["text"], ["audio"], "deepgram-aura-2"),
    entry("tts-1", ["text"], ["audio"]),
    entry("tts-1-hd", ["text"], ["audio"]),
    entry("whisper-1", ["audio"], ["text"]),
    entry("gpt-4o-transcribe", ["audio"], ["text"]),
    entry("grok-imagine-video", ["text"], ["video"]),
    entry("veo-3.1-generate-preview", ["text", "image"], ["video"])
  ]
};

describe("media catalog", () => {
  it("reads slugs and modalities from the OpenRouter-shaped listing", () => {
    const models = parseMediaListing(LISTING);
    expect(models.find((model) => model.id === "deepgram-aura-2")).toEqual({ id: "deepgram-aura-2", input: ["text"], output: ["audio"], vendor: "deepgram" });
    expect(parseMediaListing({})).toEqual([]);
  });

  it("classifies by modalities", () => {
    const models = parseMediaListing(LISTING);
    const of = (kind: Parameters<typeof servesKind>[1]) => models.filter((model) => servesKind(model, kind)).map((model) => model.id);
    expect(of("image")).toEqual(["gpt-image-1", "gpt-image-2", "gpt-image-2-flare", "grok-imagine-image"]);
    expect(of("image_edit")).toContain("stable-image-inpaint");
    expect(of("image_edit")).not.toContain("gemini-image");
    expect(of("speech")).toEqual(["deepgram-aura-2", "tts-1", "tts-1-hd"]);
    expect(of("transcription")).toEqual(["whisper-1", "gpt-4o-transcribe"]);
    expect(of("video")).toEqual(["grok-imagine-video", "veo-3.1-generate-preview"]);
  });

  it("ranks the plain, newest model of the preferred family first, and only what is listed", () => {
    const models = parseMediaListing(LISTING);
    expect(rankForKind(models, "image")[0]).toBe("gpt-image-2");
    expect(rankForKind(models, "speech")[0]).toBe("tts-1");
    expect(rankForKind(models, "transcription")[0]).toBe("whisper-1");
    expect(rankForKind(models, "video")[0]).toBe("veo-3.1-generate-preview");
    // A family that left the catalog is simply not there.
    expect(rankForKind(models.filter((model) => !model.id.startsWith("gpt-image")), "image")).toEqual(["grok-imagine-image"]);
  });

  it("has an origin only on a hosted /v1 gateway", () => {
    expect(mediaOrigin(hosted)).toBe("https://api.example");
    expect(mediaOrigin({ ...hosted, kind: "local" })).toBeUndefined();
    expect(mediaOrigin({ ...hosted, baseUrl: "https://api.example" })).toBeUndefined();
  });

  it("chooses the default or the named model, caches the listing, and lists alternatives on a miss", async () => {
    const calls: string[] = [];
    const fetch = (async (url: string, init: RequestInit) => {
      calls.push(`${url} ${(init.headers as Record<string, string>).authorization}`);
      return Response.json(LISTING);
    }) as unknown as typeof globalThis.fetch;
    const catalog = new MediaCatalog(hosted, { fetch });
    expect((await catalog.choose("image", undefined)).model).toBe("gpt-image-2");
    expect((await catalog.choose("image", "grok-imagine-image")).model).toBe("grok-imagine-image");
    await expect(catalog.choose("speech", "whisper-1")).rejects.toThrow(/not a model for speech.*Available: tts-1/);
    expect(calls).toEqual(["https://api.example/api/v1/models Bearer xpl_k"]);
    // A host's default leads when listed for the kind, and is ignored otherwise; a named model still wins.
    expect((await catalog.choose("image", undefined, undefined, "grok-imagine-image")).model).toBe("grok-imagine-image");
    expect((await catalog.choose("image", undefined, undefined, "tts-1")).model).toBe("gpt-image-2");
    expect((await catalog.choose("image", "gpt-image-2", undefined, "grok-imagine-image")).model).toBe("gpt-image-2");
  });

  it("says so when no model of a kind is listed, and retries a failed read", async () => {
    let fail = true;
    const fetch = (async () => (fail ? new Response("down", { status: 503 }) : Response.json({ data: [] }))) as unknown as typeof globalThis.fetch;
    const catalog = new MediaCatalog(hosted, { fetch });
    await expect(catalog.models()).rejects.toThrow(/503/);
    fail = false;
    await expect(catalog.choose("video", undefined)).rejects.toThrow(/No model for video generation/);
  });

  it("lets one caller stop waiting without failing the shared read", async () => {
    let answer: (value: Response) => void = () => undefined;
    const fetch = (() => new Promise<Response>((resolve) => (answer = resolve))) as unknown as typeof globalThis.fetch;
    const catalog = new MediaCatalog(hosted, { fetch });
    const controller = new AbortController();
    const first = catalog.models(controller.signal);
    const second = catalog.models();
    controller.abort();
    await expect(first).rejects.toThrow(/cancelled/);
    answer(Response.json(LISTING));
    expect((await second).length).toBe(LISTING.data.length);
  });

  it("reads a video model's published per-second price and caches it", async () => {
    const card = { providers: [{ provider: "x" }, { unit_prices: { kind: "video_second", rates: { "": 400_000_000, "1080p": 500_000_000, bad: 1.5 } } }] };
    const rates = parseVideoSecondRates(card);
    expect(rates).toEqual({ "": 400_000_000, "1080p": 500_000_000 });
    expect(videoSecondUsd(rates, "1920x1080")).toBe(0.5);
    expect(videoSecondUsd(rates, "720x1280")).toBe(0.4);
    expect(videoSecondUsd({ "1280x720": 100_000_000 }, "1280x720")).toBe(0.1);
    expect(videoSecondUsd({ "1080p": 1 }, "1280x720")).toBeUndefined();
    expect(parseVideoSecondRates({ providers: [{ unit_prices: { kind: "image", rates: { "": 1 } } }] })).toBeNull();
    const calls: string[] = [];
    const fetch = (async (url: string, init: RequestInit) => {
      calls.push(`${url} ${(init.headers as Record<string, string>).authorization}`);
      return Response.json(card);
    }) as unknown as typeof globalThis.fetch;
    const catalog = new MediaCatalog(hosted, { fetch });
    expect(await catalog.videoSecondRates("veo-3.1")).toEqual(rates);
    expect(await catalog.videoSecondRates("veo-3.1")).toEqual(rates);
    expect(calls).toEqual(["https://api.example/api/models/veo-3.1/providers Bearer xpl_k"]);
    const down = new MediaCatalog(hosted, { fetch: (async () => new Response("no", { status: 500 })) as unknown as typeof globalThis.fetch });
    expect(await down.videoSecondRates("veo-3.1")).toBeNull();
  });
});
