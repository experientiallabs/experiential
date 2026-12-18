/**
 * Which catalog models each media tool can call, and the one it uses when the agent names none.
 *
 * `GET /v1/models` is exactly what the key can call, but it does not say what a model produces.
 * The OpenRouter-shaped listing on the same origin (`GET /api/v1/models`) is the same callable set
 * with each model's `architecture.input_modalities` / `output_modalities`, under its catalog slug
 * (`canonical_slug`), so the tools classify from it. Nothing here names a model: the default is
 * whatever the listing offers for the kind, ranked by family hints that only order what is listed
 * (a family that vanishes is simply not there), so a retired model is never called.
 */

import { type GatewayConfig, trimTrailingSlashes } from "../gateway/config.js";
import { expCodeUserAgent } from "../user-agent.js";

export type MediaKind = "image" | "image_edit" | "speech" | "transcription" | "video";

/** One callable model with the modalities it reads and writes. */
export interface MediaModel {
  id: string;
  input: string[];
  output: string[];
}

/** How long one listing is reused before the gateway is asked again. */
export const MEDIA_CATALOG_TTL_MS = 5 * 60_000;
const LISTING_TIMEOUT_MS = 15_000;

const same = (values: string[], expected: string[]) => values.length === expected.length && expected.every((value) => values.includes(value));

/** Whether a listed model serves a tool's kind, by its modalities. */
export function servesKind(model: MediaModel, kind: MediaKind): boolean {
  switch (kind) {
    case "image":
      // A picture from a prompt alone (an image-in tool such as an upscaler needs a picture).
      return same(model.output, ["image"]) && same(model.input, ["text"]);
    case "image_edit":
      // The Images edit surface: a picture plus a prompt. The GPT image and Grok Imagine
      // families list text input only yet take an image on /v1/images/edits.
      return same(model.output, ["image"]) && model.input.includes("text");
    case "speech":
      return same(model.output, ["audio"]) && same(model.input, ["text"]);
    case "transcription":
      return same(model.output, ["text"]) && same(model.input, ["audio"]);
    case "video":
      return same(model.output, ["video"]) && model.input.includes("text");
  }
}

/**
 * Family hints per kind, best first: families that take the OpenAI-shaped parameters the tools
 * send (sizes, the built-in voice names). They only order what the listing has.
 */
const FAMILY_HINTS: Record<MediaKind, RegExp[]> = {
  image: [/^gpt-image-\d/, /image/],
  image_edit: [/^gpt-image-\d/, /imagine-image/],
  speech: [/^tts-\d/, /tts/],
  transcription: [/whisper/, /transcribe/],
  video: [/veo|sora/, /video/]
};

/** Natural order of version-like ids ("gpt-image-2" after "gpt-image-1.5"). */
const natural = new Intl.Collator("en", { numeric: true });

/**
 * The models of a kind, best first: by family hint, then the plain model before its variants
 * (fewer `-` segments: `gpt-image-2` before `gpt-image-2-flare`), then the newest version.
 */
export function rankForKind(models: MediaModel[], kind: MediaKind): string[] {
  const hints = FAMILY_HINTS[kind];
  const rank = (id: string) => {
    const index = hints.findIndex((hint) => hint.test(id.toLowerCase()));
    return index === -1 ? hints.length : index;
  };
  return models
    .filter((model) => servesKind(model, kind))
    .map((model) => model.id)
    .sort((a, b) => rank(a) - rank(b) || a.split("-").length - b.split("-").length || natural.compare(b, a));
}

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((entry): entry is string => typeof entry === "string") : [];
}

/** Read the OpenRouter-shaped listing into the models it names (the slug, never a spelling). */
export function parseMediaListing(body: unknown): MediaModel[] {
  const data = (body as { data?: unknown } | null)?.data;
  if (!Array.isArray(data)) return [];
  const out: MediaModel[] = [];
  const seen = new Set<string>();
  for (const entry of data) {
    const object = entry as { id?: unknown; canonical_slug?: unknown; architecture?: { input_modalities?: unknown; output_modalities?: unknown } } | null;
    const id = typeof object?.canonical_slug === "string" && object.canonical_slug !== "" ? object.canonical_slug : object?.id;
    if (typeof id !== "string" || id === "" || seen.has(id)) continue;
    seen.add(id);
    out.push({ id, input: strings(object?.architecture?.input_modalities), output: strings(object?.architecture?.output_modalities) });
  }
  return out;
}

/** The platform origin of a hosted gateway (its base URL without `/v1`), or undefined. */
export function mediaOrigin(gateway: GatewayConfig): string | undefined {
  const base = trimTrailingSlashes(gateway.baseUrl);
  if (gateway.kind !== "hosted" || !base.endsWith("/v1")) return undefined;
  return base.slice(0, -3);
}

export interface MediaCatalogOptions {
  fetch?: typeof globalThis.fetch;
  now?: () => number;
}

/** The callable media models for one gateway key, read once per few minutes. */
export class MediaCatalog {
  private cached: { at: number; models: MediaModel[] } | undefined;
  private pending: Promise<MediaModel[]> | undefined;

  constructor(
    private readonly gateway: GatewayConfig,
    private readonly options: MediaCatalogOptions = {}
  ) {}

  private async read(): Promise<MediaModel[]> {
    const origin = mediaOrigin(this.gateway);
    if (origin === undefined) throw new Error("Media tools need the hosted Experiential gateway.");
    const response = await (this.options.fetch ?? globalThis.fetch)(`${origin}/api/v1/models`, {
      headers: { accept: "application/json", authorization: `Bearer ${this.gateway.apiKey}`, "user-agent": expCodeUserAgent() },
      signal: AbortSignal.timeout(LISTING_TIMEOUT_MS)
    });
    if (!response.ok) throw new Error(`The model list could not be read (${response.status}).`);
    return parseMediaListing(await response.json());
  }

  /**
   * Every callable model with its modalities. Concurrent calls share one read, bounded by its own
   * timeout; each caller stops waiting when its own signal aborts. A failed read is retried on the
   * next call.
   */
  async models(signal?: AbortSignal): Promise<MediaModel[]> {
    const now = (this.options.now ?? Date.now)();
    if (this.cached !== undefined && now - this.cached.at < MEDIA_CATALOG_TTL_MS) return this.cached.models;
    this.pending ??= this.read()
      .then((models) => {
        this.cached = { at: now, models };
        return models;
      })
      .finally(() => {
        this.pending = undefined;
      });
    if (signal === undefined) return this.pending;
    if (signal.aborted) throw new Error("The request was cancelled.");
    return new Promise<MediaModel[]>((resolve, reject) => {
      const onAbort = () => reject(new Error("The request was cancelled."));
      signal.addEventListener("abort", onAbort, { once: true });
      this.pending!.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
    });
  }

  /**
   * The model a call uses: the one the agent named when the listing offers it for this kind,
   * else the best listed one. Throws a message that lists the alternatives otherwise.
   */
  async choose(kind: MediaKind, requested: string | undefined, signal?: AbortSignal, preferred?: string): Promise<{ model: string; others: string[] }> {
    const listed = rankForKind(await this.models(signal), kind);
    // A host's default leads when the listing offers it for this kind; otherwise it is ignored.
    const ranked = preferred !== undefined && listed.includes(preferred) ? [preferred, ...listed.filter((id) => id !== preferred)] : listed;
    if (ranked.length === 0) throw new Error(`No model for ${KIND_WORDS[kind]} is available to this key right now.`);
    const wanted = requested?.trim();
    if (wanted !== undefined && wanted !== "") {
      if (!ranked.includes(wanted)) {
        throw new Error(`${wanted} is not a model for ${KIND_WORDS[kind]} this key can call. Available: ${ranked.slice(0, 12).join(", ")}.`);
      }
      return { model: wanted, others: ranked.filter((id) => id !== wanted) };
    }
    return { model: ranked[0]!, others: ranked.slice(1) };
  }
}

export const KIND_WORDS: Record<MediaKind, string> = {
  image: "image generation",
  image_edit: "image editing",
  speech: "speech",
  transcription: "transcription",
  video: "video generation"
};
