import { useEffect, useMemo, useState } from "react";
import type { RunRecord } from "../../../../main/crew-features/shell/ledger.js";
import type { CrewBot } from "../../../../shared.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { formatCredits, SHELL, shell } from "../shell/api.js";
import { aggregate, runFacts, type DayTotal, type Insights, type RunFacts, type ShareRow } from "./aggregate.js";
import { formatDay, formatTokens } from "./format.js";

const DAYS = 30;
/** At most this many conversations are read for tokens and tools; the ledger's credits cover the rest. */
const MAX_CONVERSATIONS = 40;

/** The ledger's runs and, for the last 30 days, their events' facts. */
function useInsights(): { insights: Insights | null; runs: RunRecord[] } {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [facts, setFacts] = useState<Map<string, RunFacts>>(new Map());
  const [loaded, setLoaded] = useState(false);
  const [revision, setRevision] = useState(0);
  useCrewFeatureEvent(SHELL, "changed", () => setRevision((value) => value + 1));
  useEffect(() => {
    let current = true;
    void (async () => {
      const list = await shell.runs(500).catch(() => [] as RunRecord[]);
      const since = Date.now() - DAYS * 86_400_000;
      const conversations = [...new Set(list.filter((run) => run.startedAt >= since).map((run) => run.conversationId))].slice(0, MAX_CONVERSATIONS);
      const read = new Map<string, RunFacts>();
      await Promise.all(conversations.map(async (id) => {
        const turns = await window.desktop.history(id).catch(() => []);
        for (const turn of turns) read.set(turn.id, runFacts(turn.events));
      }));
      if (!current) return;
      setRuns(list); setFacts(read); setLoaded(true);
    })();
    return () => { current = false; };
  }, [revision]);
  const insights = useMemo(() => loaded ? aggregate(runs, facts, Date.now(), DAYS) : null, [loaded, runs, facts]);
  return { insights, runs };
}

/** Credits per day as bars; a bar's day, credits and tokens show on hover or focus. */
function DayChart({ days }: { days: DayTotal[] }) {
  const t = useT();
  const [active, setActive] = useState<number | null>(null);
  const max = Math.max(...days.map((day) => day.credits), 0);
  const width = 600, height = 120, gap = 4, bar = (width - gap * (days.length - 1)) / days.length;
  const shown = active === null ? null : days[active]!;
  return <div className="insights-chart">
    <p className="insights-chart-readout" aria-live="polite">{shown
      ? t("insights.dayLine", { day: formatDay(shown.start), credits: formatCredits(shown.credits), tokens: formatTokens(shown.tokens) })
      : t("insights.chartHint")}</p>
    <svg viewBox={`0 0 ${width} ${height + 1}`} role="group" aria-label={t("insights.perDay")} preserveAspectRatio="none" onMouseLeave={() => setActive(null)}>
      <line x1={0} x2={width} y1={height + 0.5} y2={height + 0.5} className="insights-chart-base" />
      {days.map((day, index) => {
        const h = max > 0 ? Math.max(day.credits > 0 ? 2 : 0, (day.credits / max) * (height - 4)) : 0;
        const x = index * (bar + gap);
        return <g key={day.key} tabIndex={0} role="img" aria-label={t("insights.dayLine", { day: formatDay(day.start), credits: formatCredits(day.credits), tokens: formatTokens(day.tokens) })}
          onMouseEnter={() => setActive(index)} onFocus={() => setActive(index)} onBlur={() => setActive(null)} data-active={active === index || undefined} className="insights-chart-day">
          <rect x={x} y={0} width={bar} height={height} className="insights-chart-hit" />
          <rect x={x} y={height - h} width={bar} height={h} className="insights-chart-bar" />
        </g>;
      })}
    </svg>
    {days.length > 0 && <div className="insights-chart-axis" aria-hidden>
      <span>{formatDay(days[0]!.start)}</span><span>{formatDay(days[Math.floor((days.length - 1) / 2)]!.start)}</span><span>{formatDay(days[days.length - 1]!.start)}</span>
    </div>}
  </div>;
}

function ShareList({ title, rows, name, avatar }: { title: string; rows: ShareRow[]; name: (id: string) => string; avatar?: (id: string) => CrewBot | undefined }) {
  const t = useT();
  const total = rows.reduce((sum, row) => sum + row.credits, 0);
  return <section className="insights-share" aria-label={title}>
    <h4>{title}</h4>
    {rows.length === 0 ? <p className="insights-muted">{t("insights.none")}</p> : <ul>{rows.slice(0, 6).map((row) => {
      const bot = avatar?.(row.id);
      return <li key={row.id}>
        <div className="insights-share-line">
          {bot && <BotAvatar bot={bot} size={20} />}
          <span className="insights-share-name" title={name(row.id)}>{name(row.id)}</span>
          <span className="insights-share-figure">{formatCredits(row.credits)}</span>
        </div>
        <span className="insights-share-bar" aria-hidden><i style={{ width: `${total > 0 ? Math.max(1, (row.credits / total) * 100) : 0}%` }} /></span>
      </li>;
    })}</ul>}
  </section>;
}

/** Settings → Insights: where the credits of the last 30 days went. */
export function InsightsSection({ view }: { view: CrewView }) {
  const t = useT();
  const modelName = useModelName();
  const { insights } = useInsights();
  const botName = (id: string) => view.roster.bots.find((bot) => bot.id === id)?.name ?? t("shell.removedBot");
  if (!insights) return <p className="settings-empty">{t("insights.loading")}</p>;
  const { mix } = insights;
  const known = mix.tools.credits + mix.chat.credits;
  const toolShare = known > 0 ? (mix.tools.credits / known) * 100 : 0;
  return <div className="insights-page">
    {/* The Usage page's one stat row is Spending's; the chart waits until there are three days to compare. */}
    {insights.days.filter((day) => day.credits > 0).length >= 3 && <section className="settings-group" aria-label={t("insights.last30")}>
      <DayChart days={insights.days} />
    </section>}
    <section className="settings-group insights-shares">
      <ShareList title={t("insights.byBot")} rows={insights.byBot} name={botName} avatar={(id) => view.roster.bots.find((bot) => bot.id === id)} />
      <ShareList title={t("insights.byModel")} rows={insights.byModel} name={(id) => id ? modelName(id) : t("insights.unknownModel")} />
    </section>
    <section className="settings-group" aria-label={t("insights.mix")}>
      <h4>{t("insights.mix")}</h4>
      {insights.total.runs === 0 ? <p className="settings-empty">{t("insights.none")}</p> : <>
        <span className="insights-mix-bar" role="img" aria-label={t("insights.mixLabel", { share: Math.round(toolShare) })}>
          <i data-kind="tools" style={{ width: `${toolShare}%` }} /><i data-kind="chat" style={{ width: `${known > 0 ? 100 - toolShare : 0}%` }} />
        </span>
        <div className="insights-mix-legend">
          <span data-kind="tools"><strong>{t("insights.withTools")}</strong> {t("insights.mixLine", { count: mix.tools.runs, credits: formatCredits(mix.tools.credits) })}</span>
          <span data-kind="chat"><strong>{t("insights.chatOnly")}</strong> {t("insights.mixLine", { count: mix.chat.runs, credits: formatCredits(mix.chat.credits) })}</span>
          {mix.unknown.runs > 0 && <span className="insights-muted">{t("insights.mixUnknown", { count: mix.unknown.runs })}</span>}
        </div>
      </>}
    </section>
  </div>;
}
