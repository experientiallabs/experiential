import { useEffect, useState } from "react";
import { ArrowUpRight } from "lucide-react";
import type { AccountUsage, DailyModelAllowance } from "../../shared.js";
import { accountText, type AccountText } from "./account-text.js";
import { fill } from "./settings-text.js";

const refreshInterval = 60_000;

/** The footer's figures in one locale (English unless a variant passes its own). */
function figures(locale: string) {
  const counts = new Intl.NumberFormat(locale, { maximumFractionDigits: 2 });
  const percentages = new Intl.NumberFormat(locale, { style: "percent", maximumFractionDigits: 1 });
  const credits = (value: number) => {
    const size = Math.abs(value);
    return value.toLocaleString(locale, { maximumFractionDigits: size === 0 || size >= 100 ? 0 : size < 1 ? 2 : 1 });
  };
  return {
    counts: (value: number) => counts.format(value),
    credits,
    percent: (percent: number) => percent > 0 && percent < 1 ? `<${percentages.format(0.01)}`
      : percent > 99.9 && percent < 100 ? `>${percentages.format(0.999)}` : percentages.format(percent / 100),
  };
}
type Figures = ReturnType<typeof figures>;

function usedToday(allowance: DailyModelAllowance, text: AccountText, format: Figures) {
  return fill(allowance.unit === "credits" ? text.creditsUsedToday : text.tokensUsedToday, { used: format.counts(allowance.used), limit: format.counts(allowance.limit) });
}

/** The quick view on hover or focus: every figure in full, and one way out to the website. */
function UsageCard({ balance, daily, onOpen, text, format }: { balance: number | null | undefined; daily: DailyModelAllowance[]; onOpen: () => void; text: AccountText; format: Figures }) {
  return <div className="usage-card" role="tooltip" id="account-usage-card">
    <div className="usage-card-row"><span>{text.creditBalance}</span><strong>{balance != null ? format.credits(balance) : text.unavailable}</strong></div>
    {daily.map((allowance, index) => <div className="usage-card-allowance" key={allowance.model?.slug ?? `shared-${index}`}>
      <div className="usage-card-row"><span>{allowance.model ? allowance.model.name : text.dailyPlanUsage}</span><strong>{format.percent(allowance.percent)}</strong></div>
      <div className="usage-card-bar" aria-hidden><i style={{ width: `${Math.min(100, allowance.percent)}%` }} /></div>
      <small>{usedToday(allowance, text, format)}</small>
    </div>)}
    <button type="button" className="usage-card-more" tabIndex={-1} onMouseDown={(event) => event.preventDefault()} onClick={onOpen}>{text.moreInfo}<ArrowUpRight size={12} aria-hidden /></button>
  </div>;
}

/** The account's credits and daily allowances, read now and every minute while the window is in view; undefined until the first read. */
function useAccountUsage(completedRuns: number): AccountUsage | undefined {
  const [usage, setUsage] = useState<AccountUsage>();
  useEffect(() => {
    let current = true;
    let lastRead = -Infinity;
    let revision = 0;
    function refresh() {
      if (document.hidden || Date.now() - lastRead < refreshInterval / 2) return;
      lastRead = Date.now();
      const request = ++revision;
      void window.desktop.accountUsage().then(
        (next) => { if (current && request === revision) setUsage(next); },
        () => { if (current && request === revision) setUsage({ balanceCredits: null, daily: null }); },
      );
    }
    refresh();
    const timer = window.setInterval(refresh, refreshInterval);
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      current = false;
      window.clearInterval(timer);
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [completedRuns]);
  return usage;
}

/**
 * The usage card alone, for a footer that is one account row (Crew): the row shows it on hover or
 * focus, so credits and the daily plan live in one place without taking rows of the sidebar.
 */
export function AccountUsageCard({ open, completedRuns, onOpen, text: words, locale = "en-US" }: { open: boolean; completedRuns: number; onOpen: () => void; text?: Partial<AccountText>; locale?: string }) {
  // Mounted with the row so the figures are read before the first hover.
  const usage = useAccountUsage(completedRuns);
  if (!open || usage === undefined) return null;
  return <UsageCard balance={usage.balanceCredits} daily={usage.daily ?? []} text={accountText(words)} format={figures(locale)} onOpen={onOpen} />;
}
