/**
 * The platform catalog as the fakes serve it, in the exact production shape.
 *
 * `GET /api/models` answers `{models: [{model: {...}, providers, default_provider_ids, ...}], total,
 * limit, offset, ...}` and is PAGED: `limit` defaults to 500 and may not exceed 1000, so a reader that
 * stops at the first page misses models. `GET /api/v1/models` (the OpenRouter-shaped callable
 * listing) names a model `<vendor>/<slug>` with `canonical_slug` and `architecture` modalities.
 * Rows are built from `production-catalog.json`, recorded from the hosted platform (Deepgram's
 * models really are `deepgram-aura-2` and `deepgram-nova-3`), so a test cannot invent a shape.
 */

import { readFileSync } from "node:fs";

type Raw = Record<string, unknown>;

/** A recorded answer of each catalog read (a few rows of each). */
export interface RecordedCatalog {
  page: Raw & { models: CatalogRow[] };
  listing: { data: Raw[] };
  gatewayModels: { object: string; data: Raw[] };
}

export function recordedCatalog(): RecordedCatalog {
  return JSON.parse(readFileSync(new URL("./fixtures/catalog/production-catalog.json", import.meta.url), "utf8")) as RecordedCatalog;
}

/** A row of `/api/models`: the model, its lanes, and the row's own flags. */
export interface CatalogRow extends Raw {
  model: Raw & { slug: string };
  providers: Raw[];
  default_provider_ids: string[];
}

/** The fields a test names; everything else takes the recorded production defaults. */
export interface CatalogModelFields {
  slug: string;
  display_name?: string;
  playground_agent_allowed?: boolean;
  preferred_rank?: number | null;
  input_modalities?: string[];
  output_modalities?: string[];
  /** `{tools: true}` for a chat model that calls tools (the default); `{}` for media models. */
  supported_params?: Raw;
  context_window?: number | null;
  owning_org_id?: string | null;
  maker?: string | null;
}

let counter = 0;
const uuid = () => `00000000-0000-4000-8000-${String(++counter).padStart(12, "0")}`;

/** One production-shaped catalog row (a chat model that calls tools unless the fields say otherwise). */
export function catalogRow(fields: CatalogModelFields, providers: Raw[] = []): CatalogRow {
  const id = uuid();
  const lanes = providers.length ? providers : [{ id: uuid(), model_id: id, provider: fields.maker?.toLowerCase() ?? "openai", provider_model_id: fields.slug,
    billing_source: "host_managed", status: "active", routable: true, input_nano_usd_per_million: 1_000_000_000, output_nano_usd_per_million: 4_000_000_000,
    cached_input_nano_usd_per_million: null, cache_write_input_nano_usd_per_million: null, plan_discounts: null }];
  return {
    model: {
      id, slug: fields.slug, display_name: fields.display_name ?? fields.slug, description: null, release_date: null,
      context_window: fields.context_window === undefined ? 128_000 : fields.context_window, max_output_tokens: 16_000, max_input_tokens: 112_000,
      input_modalities: fields.input_modalities ?? ["text"], output_modalities: fields.output_modalities ?? ["text"],
      supported_params: fields.supported_params ?? { tools: true, stop: true, temperature: true },
      category: null, tags: [], is_uncensored: false, playground_agent_allowed: fields.playground_agent_allowed ?? true,
      icon: null, maker: fields.maker ?? null, owning_org_id: fields.owning_org_id ?? null,
      preferred_rank: fields.preferred_rank === undefined ? null : fields.preferred_rank, status: "active",
      created_at: "2026-01-01T00:00:00+00:00", updated_at: "2026-01-01T00:00:00+00:00",
    },
    providers: lanes,
    default_provider_ids: lanes.flatMap((lane) => typeof lane.id === "string" ? [lane.id] : []).slice(0, 1),
    retention: "not_zdr", promotional_listed: false, pro_promotion: false,
  };
}

/** The route's page size rules: 500 by default, at most 1000 (a larger `limit` is a 422, as on the platform). */
export function catalogPage(rows: readonly CatalogRow[], query: URLSearchParams | Record<string, string>, extras: Raw = {}): [number, unknown] {
  const params = query instanceof URLSearchParams ? query : new URLSearchParams(query);
  const limit = params.has("limit") ? Number(params.get("limit")) : 500;
  const offset = params.has("offset") ? Number(params.get("offset")) : 0;
  if (!Number.isInteger(limit) || limit < 1 || limit > 1000 || !Number.isInteger(offset) || offset < 0) {
    return [422, { detail: [{ loc: ["query", "limit"], msg: "Input should be less than or equal to 1000", type: "less_than_equal" }] }];
  }
  return [200, { models: rows.slice(offset, offset + limit), promotions: [], providers: {}, total: rows.length, limit, offset,
    integrated_total: rows.length, plan_benefits: [], viewer_plan: null, payment_eligible_promotion_ids: null, plan_prices: null, offered_plan_prices: null, ...extras }];
}

/**
 * The OpenRouter-shaped callable listing (`GET /api/v1/models`) of the same rows. Each of `aliases`
 * (an alias name to its target slug, such as experiential-large) lists as production lists one: its
 * own id and `canonical_slug`, with its target's name and facts.
 */
export function catalogListing(rows: readonly CatalogRow[], aliases: Record<string, string> = {}): { data: Raw[] } {
  const listed = rows.flatMap((row) => [row, ...Object.entries(aliases).filter(([, slug]) => slug === row.model.slug)
    .map(([alias]): CatalogRow => ({ ...row, model: { ...row.model, slug: alias, maker: null } }))]);
  return { data: listed.map(({ model }) => {
    const vendor = typeof model.maker === "string" ? model.maker.toLowerCase() : undefined;
    const input = model.input_modalities as string[];
    const output = model.output_modalities as string[];
    return { id: vendor ? `${vendor}/${model.slug}` : model.slug, canonical_slug: model.slug, name: model.display_name, created: 0, description: null, context_length: model.context_window,
      architecture: { modality: `${input.join("+")}->${output.join("+")}`, input_modalities: input, output_modalities: output }, pricing: {}, supported_parameters: [] };
  }) };
}

/** Production's speech and transcription models, by their real ids. */
export const AUDIO_ROWS: readonly CatalogModelFields[] = [
  { slug: "deepgram-aura-2", display_name: "Deepgram Aura-2", maker: "Deepgram", input_modalities: ["text"], output_modalities: ["audio"], supported_params: {} },
  { slug: "deepgram-nova-3", display_name: "Deepgram Nova-3", maker: "Deepgram", input_modalities: ["audio"], output_modalities: ["text"], supported_params: {} },
  { slug: "eleven_flash_v2_5", display_name: "Eleven Flash v2.5", input_modalities: ["text"], output_modalities: ["audio"], supported_params: {} },
  { slug: "whisper-1", display_name: "Whisper 1", input_modalities: ["audio"], output_modalities: ["text"], supported_params: {} },
  // A chat model whose name starts like Deepgram's: never a transcription model.
  { slug: "nova-2-lite-v1", display_name: "Nova 2 Lite", maker: "Amazon", input_modalities: ["text", "image", "video", "pdf"], output_modalities: ["text"] },
];
