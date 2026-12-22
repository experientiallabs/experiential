import { useEffect, useState, type ReactNode } from "react";
import type { RunRecord } from "../../../../main/crew-features/shell/index.js";
import type { CapStatus } from "../../../../main/crew-features/shell/ledger.js";
import type { CapStops } from "../../../../main/crew-features/shell/settings.js";
import { Button, Credits, EmptyState, ModelName, SettingsRow, SettingsSection } from "../../../ui/index.js";
import { BotAvatar } from "../../Avatar.js";
import { currentLocale, useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { formatCredits, formatTime, problemOf, shell, SHELL, useShellStatus } from "./api.js";
import { SettingsLoading } from "../../../components/SettingsLoading.js";
import { CapBar, CapSummary, Select } from "./controls.js";
import { TraceDialog } from "../insights/TraceDialog.js";
import { changeFromPrevious, groupRuns, periodRange, runGroupings, sharesOf, spendPeriods, totalsOf, type RunGrouping, type ShareRow, type SpendPeriod } from "./spend-period.js";
import { UsageHeatmap } from "./usage-heatmap.js";

type T = ReturnType<typeof useT>;
const formatDay = (iso: string) => new Intl.DateTimeFormat(currentLocale() === "pt-br" ? "pt-BR" : currentLocale(), { weekday: "short", month: "short", day: "numeric" }).format(new Date(iso));
/** A cap's line: what it used, "At 90%" once it nears, and what a reached cap stops. */
export function capWords(t: T, status: CapStatus, stops: CapStops): string {
  const values = { used: formatCredits(status.spent), cap: formatCredits(status.cap.credits) };
  if (status.reached) return t(stops === "unattended" ? "roster.usage.capReachedUnattended" : "spend.capReached", values);
  const used = t("spend.capUsed", values);
  return status.ratio >= 0.8 ? `${used} ${t("roster.usage.near", { percent: Math.round(status.ratio * 100) })}` : used;
}

/** Settings > Usage: a period's spend (totals, by bot, by model, runs, CSV), then the caps and what they stop. */
export function SpendingSettings({ view }: { view: CrewView }) {
  const t = useT();
  const { status, failed, reload } = useShellStatus();
  if (!status) return <SettingsLoading failed={failed} retry={reload} />;
  const stops = status.settings.capStops;
  const stopOptions: Array<{ value: CapStops; label: string }> = [{ value: "everything", label: t("roster.usage.stopsEverything") }, { value: "unattended", label: t("roster.usage.stopsUnattended") }];
  return <>
    <PeriodSpend view={view} />
    <SettingsSection title={t("roster.usage.caps")}>
      <div className="settings-row crew-shell-cap-row">
        <div className="settings-row-copy">
          <div className="settings-row-title">{t("spend.appCap")}</div>
          <p>{status.appCap ? capWords(t, status.appCap, stops) : t("spend.appCapHint")}</p>
          {status.appCap && <CapBar ratio={status.appCap.ratio} label={t("spend.appCap")} />}
        </div>
        <CapSummary label={t("spend.appCap")} cap={status.settings.appCap} save={async (cap) => { await shell.change({ appCap: cap }); }} />
      </div>
      <SettingsRow title={t("roster.usage.stops")} description={t(stops === "unattended" ? "roster.usage.stopsUnattendedHint" : "roster.usage.stopsEverythingHint")}>
        <Select label={t("roster.usage.stops")} value={stops} options={stopOptions} onChange={(value) => void shell.change({ capStops: value })} />
      </SettingsRow>
      {view.roster.bots.map((bot) => {
        const entry = status.bots[bot.id];
        if (!entry) return null;
        // Under "Unattended work only" a capped bot still answers the person, so it is not "paused" at its cap.
        const line = entry.hold === "cap" ? stops === "unattended" ? null : t("spend.botAtCap") : entry.hold === "paused" ? t("hold.paused") : entry.hold === "all-paused" ? t("hold.allPaused") : entry.hold === "app-cap" ? t("hold.appCap") : null;
        return <div className="settings-row crew-shell-cap-row" data-bot="" key={bot.id}>
          <BotAvatar bot={bot} size={24} />
          <div className="settings-row-copy">
            <div className="settings-row-title">{bot.name}</div>
            <p>{entry.cap ? capWords(t, entry.cap, stops) : t("spend.botLine", { today: formatCredits(entry.spend.today), month: formatCredits(entry.spend.month) })}{line && <span className="crew-shell-warn"> · {line}</span>}</p>
            {entry.cap && <CapBar ratio={entry.cap.ratio} label={t("spend.capOf", { name: bot.name })} />}
          </div>
          <CapSummary label={t("spend.capOf", { name: bot.name })} cap={entry.cap?.cap ?? null} save={(cap) => shell.setCap(bot.id, cap)} />
        </div>;
      })}
    </SettingsSection>
  </>;
}

function PeriodSpend({ view }: { view: CrewView }) {
  const t = useT();
  const [period, setPeriod] = useState<SpendPeriod>("month");
  const [runs, setRuns] = useState<RunRecord[] | null>(null);
  const [previous, setPrevious] = useState(0);
  const [problem, setProblem] = useState("");
  const [exported, setExported] = useState(false);
  const [traced, setTraced] = useState<RunRecord | null>(null);
  const [grouping, setGrouping] = useState<RunGrouping>("none");
  const range = periodRange(period, Date.now());
  const load = () => {
    const now = periodRange(period, Date.now());
    void Promise.all([shell.runsBetween(now.since, now.until), shell.runsBetween(now.previous.since, now.previous.until)])
      .then(([current, before]) => { setRuns(current); setPrevious(totalsOf(before).credits); }, (error) => setProblem(problemOf(error)));
  };
  useEffect(() => { setExported(false); load(); }, [period]);
  useCrewFeatureEvent(SHELL, "changed", load);
  const botName = (id: string) => view.roster.bots.find((bot) => bot.id === id)?.name ?? t("shell.removedBot");
  const totals = totalsOf(runs ?? []);
  const change = changeFromPrevious(totals.credits, previous);
  const options = spendPeriods.map((value) => ({ value, label: t(`roster.usage.period.${value}`) }));
  return <section className="settings-group crew-usage-period" aria-label={t("roster.usage.period")}>
    <div className="crew-shell-heading">
      <Select label={t("roster.usage.period")} value={period} options={options} onChange={setPeriod} />
      <span className="crew-shell-actions">{exported && <span className="settings-value">{t("spend.exported")}</span>}
        {totals.runs > 0 && <Button size="sm" variant="ghost" onClick={() => void shell.exportSpend(range.since, range.until).then((path) => setExported(!!path), (error) => setProblem(problemOf(error)))}>{t("spend.export")}</Button>}</span>
    </div>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    {runs === null ? null : totals.runs === 0 ? <EmptyState>{t("roster.usage.nothing")}</EmptyState> : <>
      <div className="crew-shell-totals" role="group" aria-label={t("roster.usage.totals")}>
        <div><small>{t("spend.colCredits")}</small><strong><Credits credits={totals.credits} /></strong></div>
        <div><small>{t("roster.usage.runs")}</small><strong>{totals.runs}</strong></div>
        <div><small>{t("roster.usage.turns")}</small><strong>{totals.turns}</strong></div>
      </div>
      {change !== null && <p className="crew-shell-hint">{t(change > 0 ? "roster.usage.more" : change < 0 ? "roster.usage.less" : "roster.usage.same", { percent: Math.abs(change) })}</p>}
      <Shares title={t("spend.byBot")} rows={sharesOf(runs ?? [], "bot")} name={botName} />
      <Shares title={t("roster.usage.byModel")} rows={sharesOf(runs ?? [], "model")} name={(id) => <ModelName id={id} />} />
      <UsageHeatmap runs={runs ?? []} />
      <div className="crew-shell-heading"><h4>{t("spend.runs")}</h4>
        <Select label={t("roster.usage.groupBy")} value={grouping} options={runGroupings.map((value) => ({ value, label: t(`roster.usage.group.${value}`) }))} onChange={setGrouping} />
      </div>
      <table className="crew-shell-table">
        <thead><tr><th>{t("spend.colBot")}</th><th>{t("spend.colWhen")}</th><th>{t("spend.colModel")}</th><th>{t("spend.colStatus")}</th><th className="num">{t("spend.colCredits")}</th></tr></thead>
        {groupRuns((runs ?? []).slice(0, 200), grouping).map((group) => <tbody key={group.key}>
        {grouping !== "none" && <tr className="crew-usage-group"><th scope="rowgroup" colSpan={4}>{grouping === "bot" ? botName(group.key) : grouping === "model" ? (group.key ? <ModelName id={group.key} /> : t("insights.unknownModel")) : formatDay(group.key)}</th>
          <td className="num"><Credits credits={group.credits} unit={false} /></td></tr>}
        {group.runs.map((run) => <tr key={run.runId} className="insights-run-row" onClick={() => setTraced(run)}>
          <td><button type="button" className="insights-row-link" aria-label={t("insights.openTrace", { name: botName(run.botId), when: formatTime(run.startedAt) })}
            onClick={(event) => { event.stopPropagation(); setTraced(run); }}>{botName(run.botId)}</button></td>
          <td>{formatTime(run.startedAt)}</td>
          <td className="crew-shell-model">{run.models[0] ? <ModelName id={run.models[0]} /> : ""}</td>
          <td>{t(`run.${run.status ?? "running"}`)}</td>
          <td className="num"><Credits credits={run.credits} unit={false} /></td>
        </tr>)}</tbody>)}
      </table>
    </>}
    {traced && <TraceDialog run={traced} bots={view.roster.bots} close={() => setTraced(null)} />}
  </section>;
}

function Shares({ title, rows, name }: { title: string; rows: ShareRow[]; name: (id: string) => ReactNode }) {
  const total = rows.reduce((sum, row) => sum + row.credits, 0);
  if (!rows.length) return null;
  return <div className="crew-usage-shares" role="group" aria-label={title}>
    <h4>{title}</h4>
    <ul>{rows.map((row) => <li key={row.id}>
      <span className="crew-usage-share-name">{name(row.id)}</span>
      <span className="crew-usage-share-bar" aria-hidden><i style={{ width: `${total > 0 ? Math.max(2, (row.credits / total) * 100) : 0}%` }} /></span>
      <span className="crew-usage-share-figure"><Credits credits={row.credits} /></span>
    </li>)}</ul>
  </div>;
}
