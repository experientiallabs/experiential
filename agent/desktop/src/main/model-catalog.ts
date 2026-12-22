import type { GatewayConfig } from "../../../src/gateway/config.js";
import { fetchGatewayModels, type ListedModel } from "../../../src/gateway/models.js";
import { tokenPrices, type TokenPrices } from "../../../src/gateway/token-prices.js";
import { PlatformClient, platformOrigin } from "../../../src/platform/client.js";
import type { DesktopModel, PromotionStatus } from "../shared.js";
import { AccountCredits } from "./account-usage.js";

const TIERS = ["free", "pro", "max", "ultra"] as const;
type Tier = typeof TIERS[number];
const FEATURED_PLAN_DISCOUNT = 20;
interface Lane {
  id: string;
  provider: string;
  billing_source?: string;
  status?: string;
  routable?: boolean | null;
  plan_discounts?: Partial<Record<Tier, number>> | null;
  input_nano_usd_per_million?: number | null;
  output_nano_usd_per_million?: number | null;
  cached_input_nano_usd_per_million?: number | null;
  cache_write_input_nano_usd_per_million?: number | null;
}
interface Entry {
  model: {
    slug: string; display_name?: string | null; owning_org_id?: string | null; context_window?: number | null;
    /** What the model reads ("text", "image", "pdf"), and which request parameters it honors. */
    input_modalities?: string[] | null; supported_params?: { tools?: boolean | null } | null;
  };
  providers: Lane[];
  default_provider_ids?: string[];
}
interface Offer {
  id?: string;
  slugs: string[];
  listed_slugs?: string[];
  display_order: number;
  display_only?: boolean;
  free?: boolean;
  free_only_via_suffix?: boolean;
  badge_style?: string;
  percent_off?: number;
  requires_payment_method?: boolean;
  requires_payment?: boolean;
  providers?: string[];
  chip_label?: string | null;
}
interface CatalogPage {
  models: Entry[];
  promotions?: Offer[];
  total: number;
  viewer_plan?: unknown;
  payment_eligible_promotion_ids?: string[] | null;
}
interface Catalog { entries: Map<string, Entry>; offers: Offer[]; tier?: Tier; unconfirmedModels?: Set<string> }

function offerModelId(offer: Offer, slug: string): string {
  return offer.free_only_via_suffix ? slug + ":free" : slug;
}

function accountTier(value: unknown): Tier | undefined {
  return TIERS.find((tier) => tier === value);
}

async function readCatalog(client: PlatformClient): Promise<Catalog> {
  const entries = new Map<string, Entry>();
  let offers: Offer[] = [];
  let tier: Tier | undefined;
  let unconfirmedModels: Set<string> | undefined;
  let offset = 0;
  while (true) {
    const page = await client.get<CatalogPage>("/api/models", { limit: 1000, offset, include_viewer_plan: offset === 0 || undefined });
    if (!Array.isArray(page?.models)) throw new Error("Missing model catalog.");
    if (offset === 0) {
      tier = accountTier(page.viewer_plan);
      const confirmed = Array.isArray(page.payment_eligible_promotion_ids) ? new Set(page.payment_eligible_promotion_ids) : undefined;
      const visible = (page.promotions ?? []).filter((offer) => !offer.display_only && Array.isArray(offer.slugs));
      const gated = (offer: Offer) => offer.requires_payment || offer.requires_payment_method;
      if (!confirmed) {
        unconfirmedModels = new Set(visible.filter(gated).flatMap((offer) => offer.slugs.map((slug) => offerModelId(offer, slug))));
      }
      offers = visible.filter((offer) => !gated(offer) || (offer.id !== undefined && confirmed?.has(offer.id)))
        .sort((a, b) => a.display_order - b.display_order);
    }
    for (const entry of page.models) {
      const slug = entry.model?.slug;
      if (slug && (!entries.has(slug) || entry.model.owning_org_id)) entries.set(slug, entry);
    }
    offset += page.models.length;
    if (!page.models.length || offset >= page.total || !Number.isFinite(page.total)) return { entries, offers, tier, unconfirmedModels };
  }
}

interface AliasListing { aliases?: { name?: unknown; target_model_slug?: unknown; active?: unknown }[] }

/** What each of the organization's aliases (experiential-small, -medium, -large and named ones) points at right now. */
async function readAliasTargets(client: PlatformClient): Promise<Map<string, string>> {
  const listing = await client.get<AliasListing>("/api/aliases");
  const targets = new Map<string, string>();
  for (const alias of listing?.aliases ?? []) {
    if (alias.active === false || typeof alias.name !== "string" || typeof alias.target_model_slug !== "string") continue;
    targets.set(alias.name, alias.target_model_slug);
  }
  return targets;
}

function displayName(entry: Entry | undefined): string | undefined {
  const name = entry?.model.display_name?.trim();
  return name || undefined;
}

function servingLane(lane: Lane): boolean {
  return lane.billing_source !== "customer_managed" && lane.routable !== false
    && (lane.status === undefined || lane.status === "active");
}

function leadLane(entry: Entry): Lane | undefined {
  const lanes = (entry.providers ?? []).filter(servingLane);
  for (const id of entry.default_provider_ids ?? []) {
    const lane = lanes.find((candidate) => candidate.id === id);
    if (lane) return lane;
  }
  return lanes[0];
}

function percent(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 && value <= 100 ? value : 0;
}

function applyDiscount(prices: TokenPrices | undefined, discount: number): TokenPrices | undefined {
  if (!prices || !discount) return prices;
  return Object.fromEntries(Object.entries(prices).map(([key, rate]) => [key, Math.round(rate * (1 - discount / 100))]));
}

/** Join the account's display catalog to the exact aliases its local runner can use. */
export function pickerModels(listed: ListedModel[], catalog?: Catalog, tier?: Tier, aliasTargets: ReadonlyMap<string, string> = new Map()): DesktopModel[] {
  const campaigns = new Map<string, Offer[]>();
  const placement = new Map<string, number>();
  for (const offer of catalog?.offers ?? []) {
    for (const slug of offer.slugs) {
      const id = offerModelId(offer, slug);
      const covering = campaigns.get(id) ?? [];
      covering.push(offer);
      campaigns.set(id, covering);
    }
    for (const slug of offer.listed_slugs ?? offer.slugs) {
      const id = offerModelId(offer, slug);
      if (!placement.has(id)) placement.set(id, placement.size);
    }
  }
  return listed.map((model) => {
    const freeAlias = model.id.endsWith(":free");
    // An alias (experiential-large) is a request-time name for another model: describe and price that model.
    const target = aliasTargets.get(model.id);
    const entry = catalog?.entries.get(model.id) ?? (target ? catalog?.entries.get(target) : undefined)
      ?? (freeAlias ? catalog?.entries.get(model.id.slice(0, -5)) : undefined);
    const lane = entry && leadLane(entry);
    const published = tokenPrices(lane?.input_nano_usd_per_million, lane?.output_nano_usd_per_million,
      lane?.cached_input_nano_usd_per_million, lane?.cache_write_input_nano_usd_per_million);
    const prices = model.prices || published ? { ...model.prices, ...published } : undefined;
    const isPublic = entry != null && !entry.model.owning_org_id;
    const discounts = isPublic ? lane?.plan_discounts : undefined;
    // Without a reported tier only a discount shared by every plan is guaranteed.
    const planRates = tier ? [percent(discounts?.[tier])] : TIERS.map((t) => percent(discounts?.[t]));
    const plan = Math.min(...planRates);
    const offers = isPublic ? campaigns.get(model.id) ?? [] : [];
    const covers = (offer: Offer, candidate: Lane) => !offer.providers?.length || offer.providers.includes(candidate.provider);
    const eligible = offers.filter((offer) => entry?.providers.some((candidate) =>
      servingLane(candidate) && covers(offer, candidate)));
    const applicable = eligible.filter((offer) => lane && covers(offer, lane));
    const rate = (offer: Offer) => offer.free ? (offer.badge_style === "free" ? 100 : 0) : percent(offer.percent_off);
    const best = applicable.reduce<Offer | undefined>((best, offer) =>
      !best || rate(offer) > rate(best) ? offer : best, undefined);
    const discount = freeAlias ? 100 : Math.max(plan, best ? rate(best) : 0);
    const variableRate = Math.max(...planRates) > discount;
    const position = eligible.length ? placement.get(model.id) : undefined;
    // Campaign coverage and editorial placement are separate catalog fields.
    // Even a campaign with no featured slugs covers and prices its callable models.
    const band = !freeAlias && plan === 100 ? 0 : position !== undefined ? 1
      : plan >= FEATURED_PLAN_DISCOUNT ? 2 : freeAlias || eligible.length || plan > 0 ? 3 : 4;
    const order = position !== undefined && band === 1 ? position : band === 2 ? -plan : 0;
    const result: DesktopModel = {
      id: model.id, contextWindow: model.contextWindow ?? entry?.model.context_window ?? undefined,
      prices: applyDiscount(prices, discount)
    };
    // Whether the model sees pictures: the catalog's input modalities, else the gateway listing's flag.
    const modalities = entry?.model.input_modalities;
    const vision = Array.isArray(modalities) ? modalities.includes("image") : model.vision;
    if (vision !== undefined) result.vision = vision;
    if (typeof entry?.model.supported_params?.tools === "boolean") result.tools = entry.model.supported_params.tools;
    if (model.reasoning !== undefined) result.reasoning = model.reasoning;
    if (model.reasoningEfforts) result.reasoningEfforts = [...model.reasoningEfforts];
    const name = displayName(entry);
    if (target && target !== model.id) result.resolvesTo = { id: target, ...(name ? { name } : {}) };
    else if (name && name !== model.id) result.name = name;
    if (entry || freeAlias) result.discountPercent = discount;
    if (variableRate) result.priceIsUpperBound = true;
    if (band !== 4) {
      const custom = best?.chip_label?.trim();
      if (freeAlias) result.promotion = "Free alias";
      else if (best && custom && rate(best) >= plan) result.promotion = custom;
      else if (discount) result.promotion = `${discount}%${variableRate ? "+" : ""} off`;
      else if (best?.free) result.promotion = "Free allowance";
      else result.promotion = "Offer on selected providers";
    }
    return { result, band, order };
  }).sort((a, b) => a.band - b.band || a.order - b.order).map(({ result }) => result);
}

/** Refresh published fields for callable IDs while retaining their last catalog discounts and order. */
export function retainPickerDetails(previous: DesktopModel[], available: DesktopModel[]): DesktopModel[] {
  const remaining = new Map(available.map((row) => [row.id, row]));
  const retained: DesktopModel[] = [];
  for (const saved of previous) {
    const listed = remaining.get(saved.id);
    if (!listed) continue;
    remaining.delete(saved.id);
    const discount = listed.discountPercent ?? saved.discountPercent;
    const prices = applyDiscount(listed.prices, discount ?? 0);
    retained.push({
      ...saved, contextWindow: listed.contextWindow ?? saved.contextWindow,
      ...listed.reasoning !== undefined ? { reasoning: listed.reasoning } : {}, ...listed.reasoningEfforts ? { reasoningEfforts: listed.reasoningEfforts } : {},
      prices: prices ? { ...saved.prices, ...prices } : saved.prices,
      discountPercent: discount,
      priceIsUpperBound: saved.priceIsUpperBound || (prices && discount === undefined ? true : undefined)
    });
  }
  return [...retained, ...remaining.values()];
}

/** Load pricing and offers alongside the authoritative list of callable IDs. */
export async function fetchPickerModels(gateway: GatewayConfig, listing = fetchGatewayModels(gateway), previous: DesktopModel[] = [], credits = new AccountCredits()):
    Promise<{ models: DesktopModel[]; status: Exclude<PromotionStatus, "loading"> }> {
  const origin = platformOrigin(gateway);
  if (!origin) return { models: pickerModels(await listing), status: "ready" };
  const client = new PlatformClient({ origin, apiKey: gateway.apiKey });
  const [listed, catalog, aliasTargets] = await Promise.all([listing, readCatalog(client).catch(() => undefined),
    readAliasTargets(client).catch(() => new Map<string, string>())]);
  // Older gateways publish the account tier only in the credits response.
  let tier = catalog?.tier;
  if (catalog && !tier) {
    const data = await credits.get(gateway);
    tier = accountTier(data?.plan?.tier);
  }
  const models = pickerModels(listed, catalog, tier, aliasTargets);
  const hasUnknownOffer = listed.some((row) => catalog?.unconfirmedModels?.has(row.id));
  return {
    models: catalog ? models : retainPickerDetails(previous, models),
    status: catalog && tier && !hasUnknownOffer ? "ready" : "partial"
  };
}
