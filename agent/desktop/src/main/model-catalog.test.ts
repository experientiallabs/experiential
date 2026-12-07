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
  expect(models.map((model) => model.id)).toEqual(["included", "suffix:free", "base", "other-lane", "second", "suffix", "unlisted", "custom"]);
  const byId = new Map(models.map((model) => [model.id, model]));
  expect(byId.get("included")?.prices).toEqual({ input: 0, output: 0, cacheWrite: 0 });
  expect(byId.get("base")).toMatchObject({ promotion: "25% off", prices: { input: 1500000000, cacheWrite: 225000000 } });
  expect(byId.get("other-lane")).toMatchObject({ promotion: "Promotional", prices: { input: 2000000000 } });
  expect(byId.get("suffix")?.promotion).toBeUndefined();
  expect(byId.get("suffix:free")?.prices?.input).toBe(0);
  expect(byId.get("unlisted")?.promotion).toBeUndefined();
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
    if (path === "/api/models") return Response.json({ models: rows, total: rows.length, promotions });
    if (path === "/v1/models") return Response.json({ data: ids.map((id) => ({ id })) });
    if (reply === "unavailable") return new Response("", { status: 503 });
    const plan = reply === "null" ? null : reply === "unrecognized" ? { tier: "other" } : undefined;
    return Response.json({ data: { plan } });
  }));
  const { models, status } = await fetchPickerModels(gateway, undefined, ids.map((id) => ({ id })));
  expect(status).toBe("partial");
  expect(models.filter(m => m.promotion).map(m => m.id)).toEqual(["campaign", "fixed", "all-plans"]);
  expect(models.find(m => m.id === "all-plans")).toMatchObject({ promotion: "25%+ off", prices: { input: 300000000 }, priceIsUpperBound: true });
  expect(models.find(m => m.id === "fixed")).toMatchObject({ promotion: "30% off", prices: { input: 280000000 } });
  expect(models.find(m => m.id === "fixed")?.priceIsUpperBound).toBeUndefined();
  expect(models.find(m => m.id === "paid-only")?.promotion).toBeUndefined();
  expect(models.find(m => m.id === "not-callable")).toBeUndefined();
});
