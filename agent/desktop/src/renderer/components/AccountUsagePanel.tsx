import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, Gauge } from "lucide-react";
import { PLATFORM_CREDITS_URL, type AccountUsage, type DailyModelAllowance } from "../../shared.js";
import { CreditCoins } from "./CreditCoins.js";

const refreshInterval = 60_000;
const counts = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const percentages = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });

function formatCredits(value: number) {
  const size = Math.abs(value);
  return value.toLocaleString("en-US", { maximumFractionDigits: size === 0 || size >= 100 ? 0 : size < 1 ? 2 : 1 });
}
const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });
/** The sidebar figure: exact below a million, compact above so it never collides with its label. */
function summaryCredits(value: number) {
  return Math.abs(value) >= 1_000_000 ? compact.format(value) : formatCredits(value);
}
function percentFigure(percent: number) {
  return percent > 0 && percent < 1 ? "<1%" : percent > 99.9 && percent < 100 ? ">99.9%" : `${percentages.format(percent)}%`;
}

/** The quick view on hover or focus: every figure in full, and one way out to the website. */
function UsageCard({ balance, daily, onOpen }: { balance: number | null | undefined; daily: DailyModelAllowance[]; onOpen: () => void }) {
  return <div className="usage-card" role="tooltip" id="account-usage-card">
    <div className="usage-card-row"><span>Credit balance</span><strong>{balance != null ? formatCredits(balance) : "Unavailable"}</strong></div>
    {daily.map((allowance, index) => <div className="usage-card-allowance" key={allowance.model?.slug ?? `shared-${index}`}>
      <div className="usage-card-row"><span>{allowance.model ? allowance.model.name : "Daily plan usage"}</span><strong>{percentFigure(allowance.percent)}</strong></div>
      <div className="usage-card-bar" aria-hidden><i style={{ width: `${Math.min(100, allowance.percent)}%` }} /></div>
      <small>{counts.format(allowance.used)} of {counts.format(allowance.limit)} {allowance.unit} used today</small>
    </div>)}
    <button type="button" className="usage-card-more" tabIndex={-1} onMouseDown={(event) => event.preventDefault()} onClick={onOpen}>More info<ArrowUpRight size={12} aria-hidden /></button>
  </div>;
}

function AllowanceMeter({ allowance }: { allowance: DailyModelAllowance }) {
  const { percent, used, limit, unit } = allowance;
  const figure = percentFigure(percent);
  const detail = `${counts.format(used)} of ${counts.format(limit)} ${unit} used today`;
  return <div className="account-usage-meter" title={detail}>
    <div className="account-usage-row">
      <span className="account-usage-label"><Gauge size={15} strokeWidth={1.8} aria-hidden /><span>Daily plan usage</span></span>
      <span className="account-usage-figure">{figure}</span>
    </div>
    <progress aria-label="Daily plan usage" aria-valuetext={`${figure} used. ${detail}`} value={percent} max={100} />
  </div>;
}

export function AccountUsagePanel({ completedRuns, onOpen }: { completedRuns: number; onOpen: () => void }) {
  const [usage, setUsage] = useState<AccountUsage>();
  const [peek, setPeek] = useState(false);
  const leaving = useRef<number | undefined>(undefined);
  const show = () => { window.clearTimeout(leaving.current); setPeek(true); };
  const hide = () => { window.clearTimeout(leaving.current); leaving.current = window.setTimeout(() => setPeek(false), 120); };
  useEffect(() => () => window.clearTimeout(leaving.current), []);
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
  const daily = usage?.daily ?? [];
  const shared = daily.find((allowance) => !allowance.model);
  const dailyStatus = pending ? "Loading…" : usage?.daily ? "No shared daily limit" : "View on Credits";
  return <section className="account-usage" aria-label="Account usage" aria-busy={pending}
    onPointerEnter={(event) => { if (event.pointerType !== "touch" && !pending) show(); }} onPointerLeave={hide}
    onFocus={() => { if (!pending) show(); }} onBlur={hide} onKeyDown={(event) => { if (event.key === "Escape") setPeek(false); }}>
    {peek && <UsageCard balance={balance} daily={daily} onOpen={() => { setPeek(false); onOpen(); }} />}
    <a className="account-usage-link" href={PLATFORM_CREDITS_URL} aria-describedby={peek ? "account-usage-card" : undefined}
      onClick={(event) => { event.preventDefault(); onOpen(); }}>
      <div className="account-usage-row">
        <span className="account-usage-label"><CreditCoins size={15} strokeWidth={1.8} aria-hidden /><span>Credits</span></span>
        <span className="account-usage-figure">{balance != null ? summaryCredits(balance) : pending ? "…" : "Unavailable"}</span>
      </div>
      {shared ? <AllowanceMeter allowance={shared} /> :
        <div className="account-usage-row">
          <span className="account-usage-label"><Gauge size={15} strokeWidth={1.8} aria-hidden /><span>Daily plan usage</span></span>
          <span className="account-usage-figure">{dailyStatus}</span>
        </div>}
      {daily.length > (shared ? 1 : 0) && <span className="account-usage-more">
        {daily.length === 1 ? "View model limit" : `View all ${daily.length} daily limits`}<ArrowUpRight size={12} aria-hidden />
      </span>}
      <span className="sr-only">Opens the platform Credits page in your browser</span>
    </a>
  </section>;
}
