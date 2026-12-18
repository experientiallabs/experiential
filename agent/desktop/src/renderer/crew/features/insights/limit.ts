/** A run that ended because the gateway refused for the account's credits or its plan's allowance. */
export interface LimitError {
  kind: "credits" | "plan";
  /** When the allowance starts over, when the refusal said; null when unknown. */
  resetAt: number | null;
}

// A plan or promotion allowance, as opposed to a plain per-minute throttle (left to the default error text).
const PLAN_WORDS = /free_limit_reached|daily (?:plan |free )?(?:limit|allowance|usage)|allowance|plan(?:'s)? limit|usage limit|limit reached|quota|tokens per (?:hour|day)|per day/i;
const ISO = /\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2}))\b/;
// "try again in 30 minutes", "resets after 2 h", and the runner's own "asked to wait 2 hours 30 minutes".
const RELATIVE = /\b(?:in|after|wait)\s+(?:about\s+)?(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\b(?:\s+(\d+)\s*(?:minutes?|mins?)\b)?/i;

function resetTime(message: string, at: number): number | null {
  const iso = ISO.exec(message);
  if (iso) {
    const time = Date.parse(iso[1]!);
    if (Number.isFinite(time)) return time;
  }
  const relative = RELATIVE.exec(message);
  if (relative && /reset|try again|retry|available/i.test(message)) {
    const unit = relative[2]!.toLowerCase();
    const scale = unit.startsWith("h") ? 3_600_000 : unit.startsWith("m") ? 60_000 : 1000;
    return at + Number(relative[1]) * scale + (relative[3] ? Number(relative[3]) * 60_000 : 0);
  }
  return null;
}

/**
 * Classifies a run's `error` event: a credit refusal (402, `insufficient_credits`) or a plan allowance
 * refusal (a 429 that names a limit or allowance). Anything else, a plain throttle included, is null.
 */
export function classifyLimit(event: { message: string; code?: string; ts: number }): LimitError | null {
  const message = event.message ?? "";
  // The runner codes any message that mentions credits as a credit refusal, so a 429 that names an
  // allowance (and offers credits) is judged by its status first.
  const throttled = /^429\b/.test(message) || event.code === "rate_limited";
  if (throttled && !/^402\b/.test(message) && PLAN_WORDS.test(message)) return { kind: "plan", resetAt: resetTime(message, event.ts) };
  if (event.code === "insufficient_credits" || /^402\b/.test(message)) return { kind: "credits", resetAt: null };
  return null;
}
