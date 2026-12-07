import type { GatewayConfig } from "../../../src/gateway/config.js";
import { PlatformClient, platformOrigin, redactKeys } from "../../../src/platform/client.js";
import type { AccountUsage, DailyModelAllowance } from "../shared.js";

interface TokenWindow {
  window: string;
  used_tokens: number;
  limit_tokens: number;
}
interface Plan {
  allowance: { today: { used_credits: number; limit_credits: number } } | null;
  free_core: { today: TokenWindow } | null;
  included_models: { slug: string; name: string; windows: TokenWindow[] }[];
}
interface Credits {
  data?: { total_credits?: number; total_usage?: number; plan?: Plan | null };
}

function dailyAllowances(plan?: Plan | null): DailyModelAllowance[] | null {
  if (!plan || plan.free_core === undefined || plan.allowance === undefined || !Array.isArray(plan.included_models)) return null;
  const daily: { model?: DailyModelAllowance["model"]; used: number; limit: number }[] = [];
  if (plan.free_core) {
    const window = plan.free_core.today;
    if (window?.window !== "day") return null;
    daily.push({ used: window.used_tokens, limit: window.limit_tokens });
  }
  if (plan.allowance) {
    const window = plan.allowance.today;
    if (!window) return null;
    daily.push({ used: window.used_credits, limit: window.limit_credits });
  }
  for (const entry of plan.included_models) {
    if (!Array.isArray(entry?.windows)) return null;
    const window = entry.windows.find((item) => item?.window === "day");
    if (!window) continue;
    const name = entry.name || entry.slug;
    if (typeof name !== "string" || typeof entry.slug !== "string") return null;
    const model = { name: redactKeys(name).slice(0, 160), slug: redactKeys(entry.slug).slice(0, 512) };
    daily.push({ model, used: window.used_tokens, limit: window.limit_tokens });
  }
  if (daily.some(({ used, limit }) => !Number.isFinite(used) || used < 0 || !Number.isFinite(limit) || limit <= 0)) return null;
  return daily.map(({ model, used, limit }) => ({ model, percent: Math.min(used / limit, 1) * 100 }));
}

/** Read only the balance and daily limits of the currently authenticated gateway account. */
export async function readAccountUsage(gateway: GatewayConfig): Promise<AccountUsage> {
  const origin = platformOrigin(gateway);
  const unavailable = { balanceCredits: null, daily: null };
  if (!origin) return unavailable;
  const client = new PlatformClient({ origin, apiKey: gateway.apiKey, timeoutMs: 5000 });
  const response = await client.get<Credits>("/api/v1/credits").catch(() => null);
  const data = response?.data;
  if (!data) return unavailable;
  const { total_credits: granted, total_usage: spent } = data;
  // The public balance counters are USD. One Experiential credit is one cent.
  const balanceCredits = typeof granted === "number" && Number.isFinite(granted) && typeof spent === "number" && Number.isFinite(spent)
    ? (granted - spent) * 100 : null;
  return { balanceCredits, daily: dailyAllowances(data.plan) };
}
