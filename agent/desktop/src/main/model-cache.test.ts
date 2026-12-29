import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { clearModelCache, MODEL_CACHE_TTL_MS } from "../../../src/gateway/models.js";
import { DesktopModelCache } from "./model-cache.js";

const gateway = { kind: "hosted" as const, apiKey: "xpl_fixture_account_one", baseUrl: "https://desktop.example/v1" };
let root: string;
let cache: DesktopModelCache;
let changed = vi.fn();
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "desktop-model-cache-"));
  changed = vi.fn();
  cache = new DesktopModelCache(root, changed);
});
afterEach(async () => {
  await cache.close(); clearModelCache(); vi.useRealTimers(); vi.unstubAllGlobals();
  await rm(root, { recursive: true, force: true });
});
function gate() {
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  return { pending, release };
}
function models(ids: string[]) {
  return Response.json({ data: ids.map((id) => ({ id, context_window_tokens: 1000000 })) });
}
function catalog(ids: string[], input: number) {
  return Response.json({ total: ids.length, models: ids.map((slug) => ({ model: { slug },
    providers: [{ id: "primary", provider: "test", input_nano_usd_per_million: input, plan_discounts: { pro: 50 } }] })) });
}
const credits = () => Response.json({ data: { plan: { tier: "pro" } } });

it("loads before opening the picker, restores prices before the network, then publishes additions and removals", async () => {
  const details = gate(); const network = gate();
  let restart = false;
  const requests: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    requests.push(path);
    const ids = restart ? ["stay", "published"] : ["stay", "retired"];
    if (path === "/v1/models") { if (restart) await network.pending; return models(ids); }
    if (path === "/api/models") { await details.pending; return catalog(ids, restart ? 800000000 : 600000000); }
    return credits();
  }));
  expect((await cache.get(gateway, "login-one")).map(m => m.id)).toEqual(["stay", "retired"]);
  expect(requests.sort()).toEqual(["/api/models", "/v1/models"]);
  details.release();
  await vi.waitFor(async () => expect((await cache.get(gateway, "login-one"))[0]?.prices?.input).toBe(300000000));
  await cache.close();
  const files = await readdir(root);
  expect(files).toHaveLength(1);
  expect(await readFile(join(root, files[0]!), "utf8")).not.toContain(gateway.apiKey);
  restart = true; requests.length = 0; changed.mockClear();
  cache = new DesktopModelCache(root, changed);
  const cached = await cache.get(gateway, "login-one");
  expect(cached.map(m => m.id)).toEqual(["stay", "retired"]);
  expect(cached[0]).toMatchObject({ promotion: "50% off", prices: { input: 300000000 } });
  expect(await cache.get(gateway, "login-one")).toEqual(cached);
  expect(requests.filter(path => path === "/v1/models")).toHaveLength(1);
  network.release();
  await vi.waitFor(async () => {
    const next = await cache.get(gateway, "login-one");
    expect(next.map(m => m.id)).toEqual(["stay", "published"]);
    expect(next[0]?.prices?.input).toBe(400000000);
    expect(changed).toHaveBeenCalled();
  });
});

it("isolates logins with the same public prefix and ignores a previous account's delayed response", async () => {
  const late = gate(); const arrived = gate();
  vi.stubGlobal("fetch", vi.fn(async (url, init) => {
    const first = new Headers(init?.headers).get("authorization") === "Bearer " + gateway.apiKey;
    const ids = [first ? "private-one" : "private-two"];
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    if (path === "/v1/models") {
      if (first) { arrived.release(); await late.pending; }
      return models(ids);
    }
    return path === "/api/models" ? catalog(ids, 10) : credits();
  }));
  const old = cache.get(gateway, "first-login");
  await arrived.pending;
  const second = { ...gateway, apiKey: "xpl_fixture_account_two" };
  expect((await cache.get(second, "second-login")).map(m => m.id)).toEqual(["private-two"]);
  late.release(); expect(await old).toEqual([]);
  await vi.waitFor(async () => expect((await cache.get(second, "second-login"))[0]?.promotion).toBe("50% off"));
  await cache.close();
  for (const file of await readdir(root)) expect(await readFile(join(root, file), "utf8")).not.toContain("private-one");
});

it("updates fresh listing fields using saved discounts while the catalog is unavailable", async () => {
  let offline = false;
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    if (path === "/api/v1/credits") return credits();
    if (path === "/api/models") {
      if (offline) return new Response("", { status: 503 });
      return catalog(["sale", "retired"], 600_000_000);
    }
    if (!offline) return Response.json({ data: [
      { id: "plain" }, { id: "sale", context_window_tokens: 1000000, pricing: { output_nano_usd_per_million_tokens: 100_000_000 } }, { id: "retired" }
    ] });
    return Response.json({ data: ["plain", "sale", "new"].map((id) => ({
      id, context_window_tokens: 2000000,
      pricing: { output_nano_usd_per_million_tokens: 800_000_000, cached_input_nano_usd_per_million_tokens: 0 }
    })) });
  }));
  await cache.get(gateway, "account");
  await vi.waitFor(() => expect(cache.promotionStatus).toBe("ready"));
  await cache.close();
  offline = true;
  cache = new DesktopModelCache(root, changed);
  expect((await cache.get(gateway, "account"))[0]).toMatchObject({ id: "sale", contextWindow: 1000000, prices: { input: 300_000_000, output: 50_000_000 } });
  await vi.waitFor(() => expect(cache.promotionStatus).toBe("partial"));
  const updated = await cache.get(gateway, "account");
  expect(updated.map(model => model.id)).toEqual(["sale", "plain", "new"]);
  expect(updated[0]).toMatchObject({ contextWindow: 2000000, promotion: "50% off", prices: { input: 300_000_000, output: 400_000_000, cacheRead: 0 } });
  expect(updated[1]).toMatchObject({ contextWindow: 2000000, prices: { output: 800_000_000, cacheRead: 0 } });
  await cache.close();
  const [file] = await readdir(root);
  expect(JSON.parse(await readFile(join(root, file!), "utf8"))).toEqual(JSON.parse(JSON.stringify(updated)));
});

it("keeps a saved catalog across a temporary failure and drops it when the gateway refuses the login", async () => {
  let status = 200; let optionalStatus = 200;
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    if (path === "/v1/models") return status === 200 ? models(["stable"]) : new Response("", { status });
    if (optionalStatus !== 200) return new Response("", { status: optionalStatus });
    return path === "/api/models" ? catalog(["stable"], 60) : credits();
  }));
  await cache.get(gateway, "login");
  await vi.waitFor(async () => expect((await cache.get(gateway, "login"))[0]?.prices?.input).toBe(30));
  await cache.close();
  optionalStatus = 503;
  cache = new DesktopModelCache(root, changed);
  expect((await cache.get(gateway, "login"))[0]?.promotion).toBe("50% off");
  await vi.waitFor(() => expect(cache.promotionStatus).toBe("partial"));
  await cache.close();
  status = 503;
  cache = new DesktopModelCache(root, changed);
  const count = changed.mock.calls.length;
  expect((await cache.get(gateway, "login"))[0]?.id).toBe("stable");
  await vi.waitFor(() => expect(changed.mock.calls.length).toBeGreaterThan(count));
  expect((await cache.get(gateway, "login"))[0]?.prices?.input).toBe(30);
  status = 403;
  await cache.get(gateway, "login", true);
  await vi.waitFor(async () => {
    await expect(cache.get(gateway, "login")).rejects.toThrow("403");
    expect(await readdir(root)).toEqual([]);
  });
});

it("lets a manual retry publish promotions before a stalled startup request finishes", async () => {
  const arrived = gate(), late = gate();
  let listings = 0;
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    if (path === "/api/models") return catalog(["current"], 100);
    if (path === "/api/v1/credits") return credits();
    if (++listings !== 1) return models(["current"]);
    arrived.release();
    await late.pending;
    return new Response("", { status: 403 });
  }));
  const first = cache.get(gateway, "login");
  await arrived.pending;
  expect((await cache.get(gateway, "login", true))[0]?.id).toBe("current");
  await vi.waitFor(async () => expect((await cache.get(gateway, "login"))[0]?.promotion).toBe("50% off"));
  late.release();
  await first;
  expect((await cache.get(gateway, "login"))[0]?.promotion).toBe("50% off");
  expect(listings).toBe(2);
  await cache.close();
  expect(await readdir(root)).toHaveLength(1);
});

it("revalidates an open app on the five-minute interval without another picker action", async () => {
  vi.useFakeTimers();
  let ids = ["existing"];
  let listingCalls = 0;
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    if (path === "/v1/models") { listingCalls++; return models(ids); }
    return path === "/api/models" ? catalog(ids, 60) : credits();
  }));
  expect((await cache.get(gateway)).map(m => m.id)).toEqual(ids);
  await vi.advanceTimersByTimeAsync(1);
  const notified = changed.mock.calls.length;
  ids = ["existing", "new"];
  await vi.advanceTimersByTimeAsync(MODEL_CACHE_TTL_MS);
  expect(listingCalls).toBe(2);
  expect(changed.mock.calls.length).toBeGreaterThan(notified);
  expect((await cache.get(gateway)).map(m => m.id)).toEqual(ids);
});

it("repairs a saved empty promotion list, keeps the price bound on restart, and applies a newly reported tier", async () => {
  const login = "existing-login";
  const key = createHash("sha256").update(JSON.stringify([gateway.baseUrl, login])).digest("hex");
  await writeFile(join(root, "catalog-v1-" + key + ".json"), JSON.stringify([{ id: "stable", prices: { input: 200000000 } }]));
  let plan: { tier: string } | null = null;
  let details = gate();
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    if (path === "/v1/models") return models(["stable"]);
    if (path === "/api/v1/credits") return Response.json({ data: { plan } });
    await details.pending;
    return Response.json({ total: 1, models: [{ model: { slug: "stable" }, providers: [{ id: "primary", provider: "test",
      input_nano_usd_per_million: 200000000, plan_discounts: { free: 25, pro: 50, max: 75, ultra: 100 } }] }] });
  }));
  expect((await cache.get(gateway, login))[0]?.promotion).toBeUndefined();
  expect(cache.promotionStatus).toBe("loading");
  details.release();
  await vi.waitFor(async () => expect((await cache.get(gateway, login))[0]).toMatchObject({
    promotion: "25%+ off", priceIsUpperBound: true, prices: { input: 150000000 }
  }));
  expect(cache.promotionStatus).toBe("partial");
  await cache.close();
  details = gate();
  plan = { tier: "pro" };
  cache = new DesktopModelCache(root, changed);
  expect((await cache.get(gateway, login))[0]?.priceIsUpperBound).toBe(true);
  details.release();
  await vi.waitFor(async () => {
    const [model] = await cache.get(gateway, login);
    expect(model).toMatchObject({ promotion: "50% off", prices: { input: 100000000 } });
    expect(model?.priceIsUpperBound).toBeUndefined();
    expect(cache.promotionStatus).toBe("ready");
  });
});

it("retries a failed credits read immediately when the user refreshes the connection", async () => {
  let available = false;
  let creditsReads = 0;
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(String(url)).pathname;
    if (path === "/api/v1/models") return new Response("", { status: 404 });
    if (path === "/v1/models") return models(["chat"]);
    if (path === "/api/models") return catalog(["chat"], 100);
    if (path !== "/api/v1/credits") throw new Error("Unexpected request");
    creditsReads++;
    return available ? credits() : new Response(null, { status: 503 });
  }));
  await cache.get(gateway, "login");
  await vi.waitFor(() => expect(cache.promotionStatus).toBe("partial"));
  available = true;
  await cache.get(gateway, "login", true);
  await vi.waitFor(async () => expect((await cache.get(gateway, "login"))[0]?.promotion).toBe("50% off"));
  expect(creditsReads).toBe(2);
  expect(cache.promotionStatus).toBe("ready");
});
