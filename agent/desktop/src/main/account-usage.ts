import type { GatewayConfig } from "../../../src/gateway/config.js";
import { PlatformClient, platformOrigin, redactKeys } from "../../../src/platform/client.js";
import type { AccountUsage, DailyModelAllowance } from "../shared.js";

interface TokenWindow {
  window: string;
  used_tokens: number;
  limit_tokens: number;
}
interface Plan {
  tier?: unknown;
  org_wide?: TokenWindow[];
  allowance?: { today: { used_credits: number; limit_credits: number } } | null;
  free_core?: { today: TokenWindow } | null;
  included_models?: { slug: string; name: string; windows: TokenWindow[] }[];
}
interface Credits {
  data?: { total_credits?: number; total_usage?: number; plan?: Plan | null };
}

function dailyAllowances(plan?: Plan | null): DailyModelAllowance[] | null {
  if (!plan) return null;
  const daily: DailyModelAllowance[] = [];
  let invalid = false;
  function add(used: number | undefined, limit: number | undefined, unit: DailyModelAllowance["unit"], model?: DailyModelAllowance["model"]) {
    if (typeof used !== "number" || !Number.isFinite(used) || used < 0 ||
        typeof limit !== "number" || !Number.isFinite(limit) || limit <= 0) {
      invalid = true;
      return;
    }
    daily.push({ model, used, limit, unit, percent: Math.min(used / limit, 1) * 100 });
  }
  const shared = Array.isArray(plan.org_wide) && plan.org_wide.find((window) => window?.window === "day");
  if (shared) add(shared.used_tokens, shared.limit_tokens, "tokens");
  if (plan.free_core) {
    const window = plan.free_core.today;
    if (window?.window === "day") add(window.used_tokens, window.limit_tokens, "tokens");
    else invalid = true;
  }
  const models = Array.isArray(plan.included_models) ? plan.included_models : [];
  const tokenPlan = Array.isArray(plan.org_wide) && models.some((entry) =>
    typeof entry?.slug === "string" && Array.isArray(entry.windows) && entry.windows.some((window) => window?.limit_tokens > 0));
  if (!daily.length && !tokenPlan && plan.allowance) {
    add(plan.allowance.today?.used_credits, plan.allowance.today?.limit_credits, "credits");
  }
  for (const entry of models) {
    if (!Array.isArray(entry?.windows)) { invalid = true; continue; }
    const window = entry.windows.find((item) => item?.window === "day");
    if (!window) continue;
    const name = entry.name || entry.slug;
    if (typeof name !== "string" || typeof entry.slug !== "string") { invalid = true; continue; }
    add(window.used_tokens, window.limit_tokens, "tokens", { name: redactKeys(name).slice(0, 160), slug: redactKeys(entry.slug).slice(0, 512) });
  }
  if (daily.length) return daily;
  const complete = plan.free_core !== undefined && plan.allowance !== undefined && Array.isArray(plan.included_models)
    && (plan.org_wide === undefined || Array.isArray(plan.org_wide));
  return complete && !invalid ? [] : null;
}

/** Share a credits read between the model picker and the usage panel for this login. */
export class AccountCredits {
  private current?: { origin: string; key: string; freshUntil: number; data: Promise<Credits["data"]> };

  clear(): void { this.current = undefined; }

  /** Retry a completed read on demand while sharing any request still in flight. */
  expire(): void {
    if (this.current && this.current.freshUntil !== Infinity) this.clear();
  }

  async get(gateway: GatewayConfig): Promise<Credits["data"]> {
    const origin = platformOrigin(gateway);
    if (!origin) return undefined;
    const current = this.current;
    if (current && current.origin === origin && current.key === gateway.apiKey && Date.now() < current.freshUntil) {
      return current.data;
    }
    const client = new PlatformClient({ origin, apiKey: gateway.apiKey });
    const data = client.get<Credits>("/api/v1/credits").then((reply) => reply?.data, () => undefined);
    const entry = { origin, key: gateway.apiKey, freshUntil: Infinity, data };
    this.current = entry;
    const result = await data;
    entry.freshUntil = Date.now() + 30_000;
    return result;
  }
}

/** Read only the balance and daily limits of the currently authenticated gateway account. */
export async function readAccountUsage(gateway: GatewayConfig, credits = new AccountCredits()): Promise<AccountUsage> {
  const data = await credits.get(gateway);
  if (!data) return { balanceCredits: null, daily: null };
  const { total_credits: granted, total_usage: spent } = data;
  // The public balance counters are USD. One Experiential credit is one cent.
  const balanceCredits = typeof granted === "number" && Number.isFinite(granted) && typeof spent === "number" && Number.isFinite(spent)
    ? (granted - spent) * 100 : null;
  return { balanceCredits, daily: dailyAllowances(data.plan) };
}
