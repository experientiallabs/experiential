import { useEffect, useState } from "react";
import { ChevronRight } from "lucide-react";
import type { AccountUsage, DailyModelAllowance } from "../../shared.js";

const numbers = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });
const refreshInterval = 60_000;

function AllowanceMeter({ allowance, heading }: { allowance: DailyModelAllowance; heading: string }) {
  const { used, limit, unit, model } = allowance;
  const percentUsed = Math.min(100, (used * 100) / limit);
  const percent = percentUsed > 0 && percentUsed < 1 ? "<1%" : `${Math.floor(percentUsed)}%`;
  const amount = (value: number) => value >= 10_000 ? compact.format(value) : numbers.format(value);
  const exact = `${numbers.format(used)} of ${numbers.format(limit)} ${unit} used`;
  return <div className="account-usage-meter">
    <div className="account-usage-row"><span>{heading}</span><span className="account-usage-figure">{percent}</span></div>
    {model && heading !== model.name && <div className="account-usage-model" title={model.name}>{model.name}</div>}
    <progress aria-label={model ? `${model.name} daily usage` : heading} aria-valuetext={exact} value={Math.min(used, limit)} max={limit} />
    <div className="account-usage-caption" title={exact}>{amount(used)} / {amount(limit)} {unit}</div>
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
  return <section className="account-usage" aria-label="Account usage" aria-busy={pending}>
    <div className="account-usage-row">
      <span title="General-purpose credit balance">General credits</span>
      <strong className="account-usage-balance">{balance != null ? numbers.format(balance) : pending ? "…" : "Unavailable"}</strong>
    </div>
    {first ? <AllowanceMeter allowance={first} heading="Daily model usage" /> :
      <div className="account-usage-empty"><span>Daily model usage</span>
        <span>{pending ? "Loading…" : usage?.daily ? "No daily limit reported" : "Unavailable"}</span></div>}
    {other.length > 0 && <details className="account-usage-details">
      <summary><ChevronRight size={12} aria-hidden />{other.length} more daily {other.length === 1 ? "limit" : "limits"}</summary>
      <div className="account-usage-list">{other.map((allowance) =>
        <AllowanceMeter key={allowance.model?.slug ?? allowance.unit} heading={allowance.model?.name ?? "Included models"} allowance={allowance} />)}</div>
    </details>}
  </section>;
}
