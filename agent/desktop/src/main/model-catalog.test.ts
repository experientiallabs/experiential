import { afterEach, expect, it, vi } from "vitest";
import { clearModelCache } from "../../../src/gateway/models.js";
import { fetchPickerModels } from "./model-catalog.js";

const gateway = { kind: "hosted" as const, baseUrl: "https://desktop.example/v1", apiKey: "xpl_test_only" };

function row(slug: string, discount = 0) {
  return { model: { slug, context_window: 1000000 }, default_provider_ids: ["customer", "primary"], providers: [
    { id: "customer", provider: "a", billing_source: "customer_managed", input_nano_usd_per_million: 123 },
    { id: "primary", provider: "b", billing_source: "host_managed", plan_discounts: { free: 0, pro: discount },
      input_nano_usd_per_million: 2000000000, output_nano_usd_per_million: 0, cached_input_nano_usd_per_million: null,
      cache_write_input_nano_usd_per_million: 300000000 }
  ] };
}

afterEach(() => { clearModelCache(); vi.unstubAllGlobals(); });

it("joins eligible plan and listed campaigns across pages, preserving route IDs and unknown rates", async () => {
  const ids = ["base", "second", "included", "suffix", "suffix:free", "unlisted", "custom", "other-lane"];
  const offers = [
    { display_order: 5, percent_off: 25, slugs: ["base", "unlisted", "not-callable", "custom"], listed_slugs: ["base", "not-callable", "custom"], providers: ["b"] },
    { display_order: 2, free: true, free_only_via_suffix: true, slugs: ["suffix"], listed_slugs: ["suffix"] },
    { display_order: 1, percent_off: 90, slugs: ["second"], display_only: true },
    { display_order: 8, percent_off: 80, slugs: ["other-lane"], providers: ["a"] }
  ];
  const rows = [row("base", 20), row("second", 50), row("included", 100), row("suffix"), row("unlisted"), row("other-lane"),
    row("custom"), { ...row("custom"), model: { slug: "custom", owning_org_id: "example" } }];
  const fetch = vi.fn<typeof globalThis.fetch>(async (url, init) => {
    const path = new URL(String(url));
    expect(path.origin).toBe("https://desktop.example");
    expect(new Headers(init?.headers).get("authorization")).toBe("Bearer xpl_test_only");
    if (path.pathname === "/v1/models") return Response.json({ data: ids.map((id) => ({ id })) });
    if (path.pathname === "/api/v1/credits") return Response.json({ data: { plan: { tier: "pro" } } });
    expect(path.pathname).toBe("/api/models");
    const offset = Number(path.searchParams.get("offset"));
    return Response.json({ models: rows.slice(offset, offset + 4), total: rows.length, promotions: offers });
  });
  vi.stubGlobal("fetch", fetch);
  const { models, status } = await fetchPickerModels(gateway);
  expect(status).toBe("ready");
  expect(models.map((model) => model.id)).toEqual(["included", "suffix:free", "base", "second", "unlisted", "suffix", "custom", "other-lane"]);
  const byId = new Map(models.map((model) => [model.id, model]));
  expect(byId.get("included")?.prices).toEqual({ input: 0, output: 0, cacheWrite: 0 });
  expect(byId.get("base")).toMatchObject({ promotion: "25% off", prices: { input: 1500000000, cacheWrite: 225000000 } });
  expect(byId.get("other-lane")?.promotion).toBeUndefined();
  expect(byId.get("other-lane")?.prices?.input).toBe(2000000000);
  expect(byId.get("suffix")?.promotion).toBeUndefined();
  expect(byId.get("suffix:free")?.prices?.input).toBe(0);
  expect(byId.get("unlisted")?.promotion).toBe("25% off");
  expect(byId.get("custom")?.promotion).toBeUndefined();
  expect(byId.get("second")?.promotion).toBe("50% off");
});

it("keeps callable models and published rates when supplemental reads are unavailable", async () => {
  vi.stubGlobal("fetch", vi.fn(async (url) => new URL(String(url)).pathname === "/v1/models"
    ? Response.json({ data: [{ id: "model", pricing: { input_nano_usd_per_million_tokens: 0,
      cached_input_nano_usd_per_million_tokens: 7500000, output_nano_usd_per_million_tokens: null } }] })
    : new Response("", { status: 503 })));
  expect(await fetchPickerModels(gateway)).toEqual({ models: [{ id: "model", prices: { input: 0, cacheRead: 7500000 } }], status: "partial" });
});

it.each(["omitted", "null", "unrecognized", "unavailable"])("shows verified offers when the account plan is %s", async (reply) => {
  const allTiers = { free: 25, pro: 50, max: 75, ultra: 100 };
  function entry(slug: string, plan_discounts: Record<string, number>) {
    return { model: { slug }, providers: [{ id: "primary", provider: "b", input_nano_usd_per_million: 400000000, plan_discounts }] };
  }
  const rows = [entry("all-plans", allTiers), entry("fixed", { free: 30, pro: 30, max: 30, ultra: 30 }),
    entry("paid-only", { pro: 75, max: 75, ultra: 100 }), entry("campaign", {}), entry("hidden", {}),
    entry("not-callable", allTiers)];
  const ids = rows.slice(0, -1).map((row) => row.model.slug);
  const promotions = [{ slugs: ["campaign", "hidden"], listed_slugs: ["campaign"], percent_off: 40, display_order: 0 }];
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    if (path === "/api/models") return Response.json({ models: rows, total: rows.length, promotions });
    if (path === "/v1/models") return Response.json({ data: ids.map((id) => ({ id })) });
    if (reply === "unavailable") return new Response("", { status: 503 });
    const plan = reply === "null" ? null : reply === "unrecognized" ? { tier: "other" } : undefined;
    return Response.json({ data: { plan } });
  }));
  const { models, status } = await fetchPickerModels(gateway, undefined, ids.map((id) => ({ id })));
  expect(status).toBe("partial");
  expect(models.filter(m => m.promotion).map(m => m.id)).toEqual(["campaign", "fixed", "all-plans", "hidden"]);
  expect(models.find(m => m.id === "all-plans")).toMatchObject({ promotion: "25%+ off", prices: { input: 300000000 }, priceIsUpperBound: true });
  expect(models.find(m => m.id === "fixed")).toMatchObject({ promotion: "30% off", prices: { input: 280000000 } });
  expect(models.find(m => m.id === "fixed")?.priceIsUpperBound).toBeUndefined();
  expect(models.find(m => m.id === "paid-only")?.promotion).toBeUndefined();
  expect(models.find(m => m.id === "not-callable")).toBeUndefined();
});

it("uses the catalog's account tier and every covered callable model even with an empty featured list", async () => {
  const rows = [row("included", 100), row("campaign"), row("smaller", 10), row("marketing"), row("unavailable")];
  const ids = rows.slice(0, -1).map((r) => r.model.slug);
  const promotions = [
    { slugs: ["campaign", "unavailable"], listed_slugs: [], percent_off: 50, providers: ["b"], display_order: 0 },
    { slugs: ["marketing"], listed_slugs: ["marketing"], percent_off: 90, display_only: true, display_order: 1 }
  ];
  const paths: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    paths.push(path);
    if (path === "/api/models") {
      expect(new URL(String(url)).searchParams.get("include_viewer_plan")).toBe("true");
      return Response.json({ models: rows, promotions, total: rows.length, viewer_plan: "pro" });
    }
    if (path === "/v1/models") return Response.json({ data: ids.map((id) => ({ id })) });
    return new Response("", { status: 503 });
  }));
  const { models, status } = await fetchPickerModels(gateway);
  expect(paths.sort()).toEqual(["/api/models", "/v1/models"]);
  expect(status).toBe("ready");
  expect(models.filter((m) => m.promotion).map((m) => [m.id, m.promotion, m.prices?.input])).toEqual([
    ["included", "100% off", 0], ["campaign", "50% off", 1000000000], ["smaller", "10% off", 1800000000]
  ]);
});

it.each([true, false])("keeps callable free aliases in Promotional when catalog detail is available: %s", async (available) => {
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    if (path === "/v1/models") return Response.json({ data: [{ id: "base" }, { id: "base:free" }] });
    if (!available) return new Response("", { status: 503 });
    return Response.json({ viewer_plan: "pro", models: [row("base")], total: 1, promotions: [
      { slugs: ["base"], listed_slugs: [], display_order: 0, percent_off: 30 }
    ] });
  }));
  const { models } = await fetchPickerModels(gateway);
  expect(models.find((model) => model.id === "base:free")).toMatchObject({ promotion: "Free alias", discountPercent: 100 });
  expect(models.find((model) => model.id === "base")?.promotion).toBe(available ? "30% off" : undefined);
});

it("lists a covered provider offer without discounting a different default provider", async () => {
  const entry = row("multi");
  entry.providers.push({ ...entry.providers[1]!, id: "alternate", provider: "alternate" });
  vi.stubGlobal("fetch", vi.fn(async (url) => new URL(String(url)).pathname === "/api/models"
    ? Response.json({ models: [entry], total: 1, viewer_plan: "free", promotions: [
      { slugs: ["multi"], listed_slugs: [], providers: ["alternate"], percent_off: 60, display_order: 1 },
    ] })
    : Response.json({ data: [{ id: "multi" }] })));
  const { models } = await fetchPickerModels(gateway);
  expect(models[0]).toMatchObject({ promotion: "Offer on selected providers", prices: { input: 2000000000 } });
});

it.each([
  { eligible: ["offer"], allowed: true }, { eligible: [], allowed: false }, { eligible: null, allowed: false },
  { eligible: undefined, allowed: false },
])("applies a payment-gated price only with catalog confirmation (%j)", async ({ eligible, allowed }) => {
  vi.stubGlobal("fetch", vi.fn(async (url) => new URL(String(url)).pathname === "/v1/models"
    ? Response.json({ data: [{ id: "gated" }] })
    : Response.json({ models: [row("gated", 10)], total: 1, viewer_plan: "pro",
      payment_eligible_promotion_ids: eligible,
      promotions: [{ id: "offer", slugs: ["gated"], display_order: 0, requires_payment: true, free: true, badge_style: "free" }] })));
  const { models, status } = await fetchPickerModels(gateway);
  expect(status).toBe(eligible == null ? "partial" : "ready");
  expect(models[0]).toMatchObject({ promotion: allowed ? "100% off" : "10% off",
    prices: { input: allowed ? 0 : 1_800_000_000 } });
});

it.each([{ status: "disabled", routable: true }, { status: "active", routable: false }])("ignores offers on a non-serving lane (%j)", async (state) => {
  const entry = row("multi");
  const alternate = { ...entry.providers[1], ...state, id: "alternate", provider: "alternate", input_nano_usd_per_million: 1 };
  vi.stubGlobal("fetch", vi.fn(async (url) => new URL(String(url)).pathname === "/v1/models"
    ? Response.json({ data: [{ id: "multi" }] })
    : Response.json({ total: 1, viewer_plan: "free", models: [{ ...entry, providers: [alternate, ...entry.providers],
      default_provider_ids: ["alternate", "primary"] }], promotions: [
      { slugs: ["multi"], providers: ["alternate"], display_order: 0, percent_off: 80 }
    ] })));
  const { models } = await fetchPickerModels(gateway);
  expect(models[0]?.promotion).toBeUndefined();
  expect(models[0]?.prices?.input).toBe(2_000_000_000);
});

it("keeps chat pricing complete when only a non-chat offer has unknown payment eligibility", async () => {
  vi.stubGlobal("fetch", vi.fn(async (url) => new URL(String(url)).pathname === "/v1/models"
    ? Response.json({ data: [{ id: "chat" }, { id: "audio:free", supports_completions: false }] })
    : Response.json({ models: [row("chat", 20), row("audio", 0)], total: 2, viewer_plan: "pro",
      promotions: [{ id: "gated-audio", slugs: ["audio"], free_only_via_suffix: true, requires_payment: true, display_order: 0 }] })));
  const result = await fetchPickerModels(gateway);
  expect(result.status).toBe("ready");
  expect(result.models.map((model) => model.id)).toEqual(["chat"]);
});

it("describes and prices a default alias as the model it serves right now", async () => {
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/v1/models") return Response.json({ data: [{ id: "experiential-large" }, { id: "real-model" }] });
    // As production: the alias listing needs a provisioning key; the OpenRouter-shaped listing names an alias by its target's name.
    if (path === "/api/aliases") return Response.json({ error: "A provisioning key is required for this action" }, { status: 403 });
    if (path === "/api/v1/models") return Response.json({ data: [
      { id: "real-model", canonical_slug: "real-model", name: "Real Model 2" },
      { id: "experiential-large", canonical_slug: "experiential-large", name: "Real Model 2" },
    ] });
    if (path === "/api/models") return Response.json({ models: [{ ...row("real-model"), model: { slug: "real-model", display_name: "Real Model 2", context_window: 400000 } }], total: 1, viewer_plan: "pro" });
    return new Response("", { status: 503 });
  }));
  const { models } = await fetchPickerModels(gateway);
  const byId = new Map(models.map((model) => [model.id, model]));
  expect(byId.get("experiential-large")).toMatchObject({ resolvesTo: { id: "real-model", name: "Real Model 2" }, contextWindow: 400000, prices: { input: 2000000000 } });
  expect(byId.get("experiential-large")?.name).toBeUndefined();
  expect(byId.get("real-model")).toMatchObject({ name: "Real Model 2" });
  expect(byId.get("real-model")?.resolvesTo).toBeUndefined();
});

it("carries whether a model sees pictures and calls tools, from the catalog or else the listing", async () => {
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/v1/models") return Response.json({ data: [{ id: "sees" }, { id: "blind" }, { id: "listed", supports_image_input: true }] });
    if (path === "/api/models") return Response.json({ models: [
      { ...row("sees"), model: { slug: "sees", input_modalities: ["text", "image"], supported_params: { tools: true } } },
      { ...row("blind"), model: { slug: "blind", input_modalities: ["text"], supported_params: { tools: false } } },
    ], total: 2 });
    return new Response("", { status: 503 });
  }));
  const byId = new Map((await fetchPickerModels(gateway)).models.map((model) => [model.id, model]));
  expect(byId.get("sees")).toMatchObject({ vision: true, tools: true });
  expect(byId.get("blind")).toMatchObject({ vision: false, tools: false });
  expect(byId.get("listed")?.vision).toBe(true);
});
