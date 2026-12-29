/**
 * The platform catalog `GET /api/models`, read whole: every page, each row checked at the boundary.
 *
 * The answer is `{models: [{model: {...}, providers: [...], default_provider_ids}], total, ...}` and
 * is paged (`limit` at most 1000, `offset`); the first page also carries account facts (promotions,
 * the viewer's plan). Every reader of the catalog goes through `readModelListing` so no surface reads
 * a different shape or stops at the first page.
 */

/** The model half of a catalog row (only the fields readers use; the rest is ignored). */
export interface ListingModel {
  slug: string;
  display_name?: string | null;
  owning_org_id?: string | null;
  context_window?: number | null;
  /** What the model reads ("text", "image", "audio", "pdf") and writes ("text", "audio", "image", "video"). */
  input_modalities?: string[] | null;
  output_modalities?: string[] | null;
  supported_params?: { tools?: boolean | null } | null;
  /** Whether the platform lets an agent run on this model. */
  playground_agent_allowed?: boolean | null;
  /** The catalog's recommended order, lowest first; null when unranked. */
  preferred_rank?: number | null;
}

/** One catalog row: the model and its serving lanes (`Lane` is the reader's own view of a lane). */
export interface ListingEntry<Lane = Record<string, unknown>> {
  model: ListingModel;
  providers: Lane[];
  default_provider_ids?: string[];
}

/** The whole catalog: rows by slug (an organization's own row wins over the public one) and the first page's extras. */
export interface ModelListing<Lane = Record<string, unknown>> {
  entries: Map<string, ListingEntry<Lane>>;
  first: Record<string, unknown>;
}

/** The largest page the route serves. */
export const MODEL_LISTING_PAGE = 1000;

type Raw = Record<string, unknown>;
const isObject = (value: unknown): value is Raw => typeof value === "object" && value !== null && !Array.isArray(value);

/** One row, or undefined when it has no model slug. */
export function listingEntry<Lane = Record<string, unknown>>(value: unknown): ListingEntry<Lane> | undefined {
  if (!isObject(value) || !isObject(value.model) || typeof value.model.slug !== "string" || value.model.slug === "") return undefined;
  return {
    model: value.model as unknown as ListingModel,
    providers: Array.isArray(value.providers) ? value.providers.filter(isObject) as Lane[] : [],
    ...Array.isArray(value.default_provider_ids) ? { default_provider_ids: value.default_provider_ids.filter((id): id is string => typeof id === "string") } : {},
  };
}

/** The display name a row publishes, or undefined. */
export function listingName(entry: ListingEntry<unknown> | undefined): string | undefined {
  const name = entry?.model.display_name;
  return typeof name === "string" && name.trim() !== "" ? name.trim() : undefined;
}

/**
 * Reads every page. `get` performs one GET of `/api/models` with the query; `firstQuery` is added
 * to the first page only (e.g. `include_viewer_plan`). Throws when a page is not the catalog shape.
 */
export async function readModelListing<Lane = Record<string, unknown>>(
  get: (path: string, query: Record<string, string | number | boolean | undefined>) => Promise<unknown>,
  firstQuery: Record<string, string | number | boolean | undefined> = {},
): Promise<ModelListing<Lane>> {
  const entries = new Map<string, ListingEntry<Lane>>();
  let first: Raw = {};
  let offset = 0;
  while (true) {
    const page = await get("/api/models", { limit: MODEL_LISTING_PAGE, offset, ...offset === 0 ? firstQuery : {} });
    if (!isObject(page) || !Array.isArray(page.models)) throw new Error("The model catalog answer was not readable.");
    if (offset === 0) first = page;
    for (const raw of page.models) {
      const entry = listingEntry<Lane>(raw);
      const slug = entry?.model.slug;
      if (entry && slug && (!entries.has(slug) || entry.model.owning_org_id)) entries.set(slug, entry);
    }
    offset += page.models.length;
    const total = page.total;
    if (page.models.length === 0 || typeof total !== "number" || !Number.isFinite(total) || offset >= total) return { entries, first };
  }
}
