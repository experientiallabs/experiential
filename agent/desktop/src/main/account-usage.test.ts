import { afterEach, expect, it, vi } from "vitest";
import { readAccountUsage } from "./account-usage.js";

const gateway = { kind: "hosted" as const, baseUrl: "https://desktop.example/v1", apiKey: "xpl_test_only" };
const plan = { allowance: null, free_core: null, included_models: [] };

function respond(data: unknown) {
  const fetch = vi.fn<typeof globalThis.fetch>(async () => Response.json({ data }));
  vi.stubGlobal("fetch", fetch);
  return fetch;
}
afterEach(() => vi.unstubAllGlobals());

it("reads the signed-in balance in cents and the shared daily token allowance once", async () => {
  const fetch = respond({ total_credits: 25, total_usage: 12.6, plan: { ...plan, free_core: {
    today: { window: "day", used_tokens: 84_000, limit_tokens: 200_000 }
  } } });
  expect(await readAccountUsage(gateway)).toEqual({ balanceCredits: 1240, daily: [{ percent: 42, used: 84_000, limit: 200_000, unit: "tokens" }] });
  expect(fetch).toHaveBeenCalledTimes(1);
  const [url, init] = fetch.mock.calls[0]!;
  expect(url).toBe("https://desktop.example/api/v1/credits");
  expect(new Headers(init?.headers).get("authorization")).toBe(`Bearer ${gateway.apiKey}`);
});

it("preserves a paid pool and separate daily model limits, excluding hourly and monthly usage", async () => {
  respond({ total_credits: 0, total_usage: 0.5, plan: { ...plan,
    allowance: { today: { used_credits: 0, limit_credits: 800 }, billing_cycle: { used_credits: 99, limit_credits: 900 } },
    included_models: [
      { slug: "a", name: "Model A", windows: [{ window: "5h", used_tokens: 5, limit_tokens: 10 }, { window: "day", used_tokens: 11, limit_tokens: 10 }] },
      { slug: "b", name: "Model B", windows: [{ window: "month", used_tokens: 1, limit_tokens: 10 }] },
    ],
  } });
  expect(await readAccountUsage(gateway)).toEqual({ balanceCredits: -50, daily: [
    { percent: 0, used: 0, limit: 800, unit: "credits" },
    { model: { name: "Model A", slug: "a" }, percent: 100, used: 11, limit: 10, unit: "tokens" },
  ] });
});

it("distinguishes zero, no daily limit, and a missing or unreadable allowance", async () => {
  respond({ total_credits: 0, total_usage: 0, plan: null });
  expect(await readAccountUsage(gateway)).toEqual({ balanceCredits: 0, daily: null });
  respond({ plan });
  expect(await readAccountUsage(gateway)).toEqual({ balanceCredits: null, daily: [] });
  respond({ total_credits: 1, total_usage: 0, plan: { ...plan, free_core: { today: { window: "day", limit_tokens: 0, used_tokens: 0 } } } });
  expect(await readAccountUsage(gateway)).toEqual({ balanceCredits: 100, daily: null });
  vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 403 })));
  expect(await readAccountUsage(gateway)).toEqual({ balanceCredits: null, daily: null });
});

it("uses the shared day measured across included models before the legacy credit allowance", async () => {
  respond({ plan: { ...plan,
    org_wide: [{ window: "5h", used_tokens: 80, limit_tokens: 100 }, { window: "day", used_tokens: 37, limit_tokens: 200 }],
    allowance: { today: { used_credits: 8, limit_credits: 10 } },
    included_models: [{ slug: "a", name: "A", windows: [{ window: "day", used_tokens: 1, limit_tokens: 8 }] }],
  } });
  expect((await readAccountUsage(gateway)).daily).toEqual([
    { percent: 18.5, used: 37, limit: 200, unit: "tokens" }, { percent: 12.5, used: 1, limit: 8, unit: "tokens", model: { slug: "a", name: "A" } },
  ]);
});

it("shows a valid credit day when token details are absent or a sibling window is malformed", async () => {
  const allowance = { today: { used_credits: 15, limit_credits: 60 } };
  respond({ plan: { tier: "max", allowance } });
  expect((await readAccountUsage(gateway)).daily).toEqual([{ percent: 25, used: 15, limit: 60, unit: "credits" }]);
  respond({ plan: { allowance, included_models: [{ windows: null }], org_wide: [] } });
  expect((await readAccountUsage(gateway)).daily).toEqual([{ percent: 25, used: 15, limit: 60, unit: "credits" }]);
  respond({ plan: { tier: "max" } });
  expect((await readAccountUsage(gateway)).daily).toBeNull();
});

it("keeps a token plan's individual limits separate when the workspace has no shared daily window", async () => {
  respond({ plan: { ...plan,
    org_wide: [{ window: "5h", used_tokens: 3, limit_tokens: 100 }],
    allowance: { today: { used_credits: 7, limit_credits: 10 } },
    included_models: [{ name: "A", slug: "a", windows: [{ window: "day", used_tokens: 4, limit_tokens: 20 }] }],
  } });
  expect((await readAccountUsage(gateway)).daily).toEqual([
    { percent: 20, used: 4, limit: 20, unit: "tokens", model: { name: "A", slug: "a" } },
  ]);
});
