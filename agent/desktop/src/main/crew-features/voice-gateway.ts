import type { GatewayConfig } from "../../../../src/gateway/config.js";
import { fetchGatewayModels } from "../../../../src/gateway/models.js";
import { MediaCatalog, rankForKind, videoSecondUsd } from "../../../../src/media/catalog.js";
import { sniffMime } from "../../../../src/media/files.js";
import { MediaCallError, MediaGateway } from "../../../../src/media/gateway.js";
import { audioModels, MAX_RECORDING_BYTES, MAX_UTTERANCE_CHARS, type MediaCatalogView, type MediaSettings } from "../../crew-media.js";

/** How long one listing is reused. */
const LISTING_TTL_MS = 2 * 60_000;

/**
 * Crew's own calls to the gateway's audio and image surfaces, with the signed-in key: read aloud,
 * dictation and calls (`/v1/audio/speech`, `/v1/audio/transcriptions`) and bot avatars
 * (`/v1/images/generations`). The bots' own media tools run in the runner, not here.
 */
export class VoiceGateway {
  private listing: { key: string; at: number; view: Promise<MediaCatalogView> } | undefined;
  private catalogs = new Map<string, MediaCatalog>();
  constructor(private readonly gateway: () => Promise<GatewayConfig>, private readonly fetchImpl: typeof globalThis.fetch = globalThis.fetch) {}

  private async client() {
    const config = await this.gateway();
    return { config, gateway: new MediaGateway(config, { fetch: this.fetchImpl }) };
  }

  /**
   * The models the key can call for each surface, from the listing with modalities (the same one the
   * bots' media tools choose from, so a default chosen here is honored): speech is text in, audio out
   * (Deepgram's Aura first, and only models whose voices we offer); transcription is audio in, text
   * out (Deepgram's Nova-3 first). Without that listing, `GET /v1/models` ids by their real names.
   */
  catalog(refresh = false): Promise<MediaCatalogView> {
    const now = Date.now();
    return this.gateway().then((config) => {
      if (!refresh && this.listing?.key === config.apiKey && now - this.listing.at < LISTING_TTL_MS) return this.listing.view;
      const view = this.read(config);
      this.listing = { key: config.apiKey, at: now, view };
      view.catch(() => { if (this.listing?.view === view) this.listing = undefined; });
      return view;
    });
  }

  private async read(config: GatewayConfig): Promise<MediaCatalogView> {
    const gateway = new MediaGateway(config, { fetch: this.fetchImpl });
    let catalog = this.catalogs.get(config.apiKey);
    if (!catalog) { catalog = new MediaCatalog(config, { fetch: this.fetchImpl }); this.catalogs.clear(); this.catalogs.set(config.apiKey, catalog); }
    const listing = await catalog.models().catch(() => null);
    const audio = audioModels(listing ?? ((await gateway.getJson<{ data?: { id?: unknown }[] }>("/models")).data ?? [])
      .flatMap((entry) => typeof entry.id === "string" ? [entry.id] : []));
    const seeing = (await fetchGatewayModels(config, { fetch: this.fetchImpl }).catch(() => [])).filter((model) => model.vision === true).map((model) => model.id);
    try {
      const models = await catalog.models();
      const video = rankForKind(models, "video");
      // Clips are priced per second: the settings show each model's price beside its name.
      const prices = await Promise.all(video.slice(0, 12).map(async (model) => [model, videoSecondUsd(await catalog.videoSecondRates(model).catch(() => null), "1280x720")] as const));
      const videoCreditsPerSecond = Object.fromEntries(prices.flatMap(([model, usd]) => usd === undefined ? [] : [[model, Math.round(usd * 100 * 100) / 100]]));
      return { ...audio, seeing, image: rankForKind(models, "image"), video, videoCreditsPerSecond, problem: null };
    } catch (error) {
      return { ...audio, seeing, image: [], video: [], problem: (error as Error).message };
    }
  }

  /** The model a surface uses: the chosen one when listed, else the first listed. */
  async model(kind: "speech" | "transcription" | "image" | "video", chosen: string | null): Promise<string> {
    const listed = (await this.catalog())[kind];
    if (chosen && listed.includes(chosen)) return chosen;
    const first = listed[0];
    if (!first) throw new MediaCallError(kind === "speech" ? "No voice model is available to this key. Check Settings > Voice."
      : kind === "transcription" ? "No speech recognition model is available to this key. Check Settings > Voice."
        : `No ${kind} model is available to this key.`, 409);
    return first;
  }

  /** One utterance as audio. */
  async speak(settings: MediaSettings, text: string, voice: string, signal?: AbortSignal): Promise<{ audio: Uint8Array; mimeType: string }> {
    const input = text.trim();
    if (!input) throw new MediaCallError("There is nothing to read aloud.", 400);
    if (input.length > MAX_UTTERANCE_CHARS * 4) throw new MediaCallError(`One utterance is limited to ${MAX_UTTERANCE_CHARS * 4} characters.`, 413);
    const model = await this.model("speech", settings.speechModel);
    const { gateway } = await this.client();
    const answer = await gateway.bytes("/audio/speech", { model, input, voice, response_format: "mp3" }, signal);
    const sniffed = sniffMime(answer.bytes);
    if (!sniffed?.mime.startsWith("audio/")) throw new MediaCallError("The voice model did not return audio.", 200);
    return { audio: answer.bytes, mimeType: sniffed.mime };
  }

  /** A recording's words. */
  async transcribe(settings: MediaSettings, audio: Uint8Array, mimeType: string, signal?: AbortSignal): Promise<string> {
    if (audio.byteLength === 0) throw new MediaCallError("Nothing was recorded.", 400);
    if (audio.byteLength > MAX_RECORDING_BYTES) throw new MediaCallError("That recording is too long. Keep it under six minutes.", 413);
    if (!/^audio\/(wav|webm|ogg|mpeg|mp4)$/.test(mimeType)) throw new MediaCallError("Recordings are WAV, WebM, Ogg, MP3 or MP4 audio.", 415);
    const model = await this.model("transcription", settings.transcriptionModel);
    const { gateway } = await this.client();
    const form = new FormData();
    form.set("model", model);
    form.set("file", new Blob([Buffer.from(audio)], { type: mimeType }), `recording.${mimeType.split("/")[1]}`);
    form.set("response_format", "json");
    if (settings.language) form.set("language", settings.language);
    const answer = await gateway.postForm<{ text?: unknown }>("/audio/transcriptions", form, signal);
    if (typeof answer.text !== "string") throw new MediaCallError("The speech model returned no transcript.", 200);
    return answer.text.trim();
  }

  /** One square picture from a description, as image bytes. */
  async image(model: string | null, prompt: string, quality?: "low" | "medium" | "high"): Promise<Uint8Array> {
    const chosen = await this.model("image", model);
    const { gateway } = await this.client();
    const answer = await gateway.postJson<{ data?: { b64_json?: unknown }[] }>("/images/generations", { model: chosen, prompt, n: 1, size: "1024x1024", ...(quality ? { quality } : {}) });
    const encoded = answer.data?.[0]?.b64_json;
    if (typeof encoded !== "string" || encoded === "") throw new MediaCallError("The image model returned no picture.", 200);
    const bytes = new Uint8Array(Buffer.from(encoded, "base64"));
    if (!sniffMime(bytes)?.mime.startsWith("image/")) throw new MediaCallError("The image model returned something that is not a picture.", 200);
    return bytes;
  }

  /** Reads the caller's clip jobs (one at most): proves the clips surface answers without making one. */
  async videosAnswer(): Promise<void> {
    const { gateway } = await this.client();
    await gateway.getJson("/videos?limit=1");
  }
}
