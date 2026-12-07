import { useEffect, useState } from "react";
import { ChevronRight, Gauge } from "lucide-react";
import type { AccountUsage, DailyModelAllowance } from "../../shared.js";
import { CreditCoins } from "./CreditCoins.js";

const refreshInterval = 60_000;

function formatCredits(value: number) {
  const size = Math.abs(value);
  return value.toLocaleString("en-US", { maximumFractionDigits: size === 0 || size >= 100 ? 0 : size < 1 ? 2 : 1 });
}

function AllowanceMeter({ allowance, primary = false }: { allowance: DailyModelAllowance; primary?: boolean }) {
  const { percent, model } = allowance;
  const label = primary ? "Daily plan usage" : model?.name ?? "Included models";
  const figure = percent > 0 && percent < 1 ? "<1%" : `${percent >= 100 ? 100 : Math.min(99, Math.round(percent))}%`;
  return <div className="account-usage-meter">
    <div className="account-usage-row">
      <span className="account-usage-label">{primary && <Gauge size={15} strokeWidth={1.8} aria-hidden />}{label}</span>
      <span className="account-usage-figure">{figure}</span>
    </div>
    {primary && model && <div className="account-usage-model" title={model.name}>{model.name}</div>}
    <progress aria-label={model ? `${model.name} daily usage` : label} aria-valuetext={`${figure} used`} value={percent} max={100} />
  </div>;
}

export function AccountUsagePanel({ completedRuns }: { completedRuns: number }) {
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

  const pending = usage === undefined;
  const balance = usage?.balanceCredits;
  const [first, ...other] = usage?.daily ?? [];
  const dailyStatus = pending ? "Loading" : usage?.daily ? "No daily limit reported" : "Unavailable";
  return <section className="account-usage" aria-label="Account usage" aria-busy={pending}>
    <div className="account-usage-row" title="General-purpose credit balance">
      <span className="account-usage-label"><CreditCoins size={15} strokeWidth={1.8} aria-hidden />Credits</span>
      <span className="account-usage-figure">{balance != null ? formatCredits(balance) : pending ? "…" : "Unavailable"}</span>
    </div>
    {first ? <AllowanceMeter allowance={first} primary /> :
      <div className="account-usage-row">
        <span className="account-usage-label"><Gauge size={15} strokeWidth={1.8} aria-hidden />Daily plan usage</span>
        <span className="account-usage-figure" title={dailyStatus}>
          <span aria-hidden>{pending ? "…" : "N/A"}</span>
          <span className="sr-only">{dailyStatus}</span>
        </span></div>}
    {other.length > 0 && <details className="account-usage-details">
      <summary><ChevronRight size={12} aria-hidden />{other.length} more daily {other.length === 1 ? "limit" : "limits"}</summary>
      <div className="account-usage-list">{other.map((allowance) =>
        <AllowanceMeter key={allowance.model?.slug ?? "shared"} allowance={allowance} />)}</div>
    </details>}
  </section>;
}
