import type { RunEvent, Turn } from "../../../../shared.js";
import { t } from "../../locales/use-locale.js";

type Retrying = Extract<RunEvent, { type: "retrying" }>;
type Compacted = Extract<RunEvent, { type: "compacted" }>;

/** What went wrong before a retry, in words: the gateway, a rate limit, the network, or an error. */
export function retryCause(reason: string): string {
  if (/\b429\b|rate.?limit|too many requests/i.test(reason)) return t("chat.runtime.cause.rate");
  if (/\b5\d\d\b|gateway|overloaded|unavailable/i.test(reason)) return t("chat.runtime.cause.gateway");
  if (/network|fetch failed|ECONN|ETIMEDOUT|socket|timed? ?out/i.test(reason)) return t("chat.runtime.cause.network");
  return t("chat.runtime.cause.error");
}

/** The one retry line of a turn: drawn at its latest retry only, so three tries read as one line that counts. */
export function retryLine(event: RunEvent, turn: Turn): string | null {
  if (event.type !== "retrying" || turn.events.findLast((item) => item.type === "retrying") !== event) return null;
  const retry = event as Retrying;
  return t("chat.runtime.retrying", { attempt: retry.attempt, max: retry.maxAttempts, cause: retryCause(retry.reason) });
}

/** The line where earlier messages were summarized to make room. */
export function compactedLine(event: RunEvent): string | null {
  if (event.type !== "compacted") return null;
  const compacted = event as Compacted;
  if (compacted.failed) return t("chat.runtime.compactFailed");
  return compacted.tokensBefore ? t("chat.runtime.compactedTokens", { tokens: compacted.tokensBefore.toLocaleString() }) : t("chat.runtime.compacted");
}
