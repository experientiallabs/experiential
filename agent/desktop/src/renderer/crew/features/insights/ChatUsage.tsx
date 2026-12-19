import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { formatPercent, formatTokens } from "./format.js";
import { chatModels } from "./LimitCard.js";
import { allowanceFor, useAccountUsage, usageState } from "./usage.js";

/** A ring beside the model name: the share of today's plan allowance this chat's model has used. */
export function UsageRing({ view }: { view: CrewView }) {
  const t = useT();
  const usage = useAccountUsage();
  const allowance = allowanceFor(usage?.daily, chatModels(view));
  const percent = Math.max(0, allowance?.percent ?? 0);
  const state = usageState(percent);
  const label = t("insights.ring.label", { percent: formatPercent(percent) });
  const detail = allowance ? t("insights.ring.detail", { used: formatTokens(allowance.used), limit: formatTokens(allowance.limit), unit: t(allowance.unit === "credits" ? "insights.ring.credits" : "insights.ring.tokens") }) : "";
  // Plan usage lives in the sidebar; the ring shows in the box only near or at the limit.
  if (!allowance || state === "ok") return null;
  const radius = 6, circumference = 2 * Math.PI * radius;
  return <span className="insights-ring" data-state={state} role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(Math.min(100, percent))}
    aria-valuetext={`${formatPercent(percent)}. ${detail}`} title={`${label}. ${detail}`} tabIndex={0}>
    <svg width={16} height={16} viewBox="0 0 16 16" aria-hidden>
      <circle cx={8} cy={8} r={radius} className="insights-ring-track" />
      <circle cx={8} cy={8} r={radius} className="insights-ring-value" strokeDasharray={`${(Math.min(100, percent) / 100) * circumference} ${circumference}`} transform="rotate(-90 8 8)" />
    </svg>
  </span>;
}
