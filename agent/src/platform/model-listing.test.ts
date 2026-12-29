import { describe, expect, it } from "vitest";
import { catalogPage, catalogRow, recordedCatalog, type CatalogRow } from "../testing/fake-catalog.js";
import { agentModels, recommendedModel } from "./cloud-agents-types.js";
import { MODEL_LISTING_PAGE, readModelListing } from "./model-listing.js";

/** A GET that answers from rows with the route's own paging rules; `cap` mimics a server that serves fewer per page. */
function serve(rows: CatalogRow[], cap = MODEL_LISTING_PAGE, extras: Record<string, unknown> = {}) {
  const asked: Record<string, unknown>[] = [];
  const get = async (_path: string, query: Record<string, string | number | boolean | undefined>) => {
    asked.push(query);
    const params = Object.fromEntries(Object.entries(query).flatMap(([key, value]) => value === undefined ? [] : [[key, String(key === "limit" ? Math.min(Number(value), cap) : value)]]));
    const [status, body] = catalogPage(rows, params, extras);
    if (status !== 200) throw new Error(`answered ${status}`);
    return body;
  };
  return { get, asked };
}

describe("the /api/models contract", () => {
  it("reads the recorded production answer: nested model objects, display names, Deepgram's real ids", async () => {
    const recorded = recordedCatalog();
    // The recorded page keeps every top-level key production sends.
    expect(Object.keys(recorded.page)).toEqual(expect.arrayContaining(["models", "promotions", "providers", "total", "limit", "offset", "viewer_plan"]));
    const { entries } = await readModelListing(async () => recorded.page);
    expect([...entries.keys()]).toContain("deepgram-aura-2");
    expect([...entries.keys()]).toContain("deepgram-nova-3");
    const models = agentModels(entries.values());
    // Only chat models that call tools: never speech, transcription or embeddings rows, even though the platform admits them.
    expect(models).toEqual([
      { slug: "claude-opus-5.5", name: "Claude Opus 5.5", rank: 0 },
      { slug: "gpt-6.2-sol", name: "GPT-6.2 Sol", rank: 1 },
      { slug: "nova-2-lite-v1", name: "Nova 2 Lite", rank: null },
    ]);
    expect(recommendedModel(models)?.name).toBe("Claude Opus 5.5");
  });

  it("follows every page (production has more models than one page holds)", async () => {
    const rows = Array.from({ length: 1_234 }, (_, index) => catalogRow({ slug: `model-${index}`, display_name: `Model ${index}` }));
    const full = serve(rows);
    expect((await readModelListing(full.get)).entries.size).toBe(1_234);
    expect(full.asked.map((query) => query.offset)).toEqual([0, 1_000]);
    // A server that serves 500 a page (the route's default) is read to the end too.
    const small = serve(rows, 500);
    expect((await readModelListing(small.get)).entries.size).toBe(1_234);
    expect(small.asked.map((query) => query.offset)).toEqual([0, 500, 1_000]);
  });

  it("sends the first-page query once, keeps the first page's extras, and prefers the organization's own row", async () => {
    const rows = [catalogRow({ slug: "a" }), catalogRow({ slug: "a", owning_org_id: "org-1", display_name: "Ours" })];
    const { get, asked } = serve(rows, 1, { viewer_plan: "pro" });
    const listing = await readModelListing(get, { include_viewer_plan: true });
    expect(asked.map((query) => query.include_viewer_plan)).toEqual([true, undefined]);
    expect(listing.first.viewer_plan).toBe("pro");
    expect(listing.entries.get("a")?.model.display_name).toBe("Ours");
  });

  it("refuses an answer that is not the catalog shape", async () => {
    await expect(readModelListing(async () => ({ data: [] }))).rejects.toThrow(/not readable/);
  });
});
