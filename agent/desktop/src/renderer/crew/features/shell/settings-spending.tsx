import { useEffect, useState } from "react";
import type { RunRecord } from "../../../../main/crew-features/shell/index.js";
import { Button, Credits, EmptyState, ModelName, SettingsSection } from "../../../ui/index.js";
import { BotAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { formatCredits, formatTime, problemOf, shell, SHELL, useShellStatus } from "./api.js";
import { SettingsLoading } from "../../../components/SettingsLoading.js";
import { CapBar, CapSummary } from "./controls.js";
import { TraceDialog } from "../insights/TraceDialog.js";

export function SpendingSettings({ view }: { view: CrewView }) {
  const t = useT();
  const { status, failed, reload } = useShellStatus();
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [problem, setProblem] = useState("");
  const [exported, setExported] = useState("");
  const [traced, setTraced] = useState<RunRecord | null>(null);
  const loadRuns = () => void shell.runs(30).then(setRuns, () => {});
  useEffect(loadRuns, []);
  useCrewFeatureEvent(SHELL, "changed", loadRuns);
  if (!status) return <SettingsLoading failed={failed} retry={reload} />;
  const botName = (id: string) => view.roster.bots.find((bot) => bot.id === id)?.name ?? t("shell.removedBot");
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsSection>
      <div className="crew-shell-totals" role="group" aria-label={t("spend.totals")}>
        <div><small>{t("spend.today")}</small><strong><Credits credits={status.appSpend.today} /></strong></div>
        <div><small>{t("spend.month")}</small><strong><Credits credits={status.appSpend.month} /></strong></div>
        <div><small>{t("spend.total")}</small><strong><Credits credits={status.appSpend.total} /></strong></div>
      </div>
      <div className="settings-row crew-shell-cap-row">
        <div className="settings-row-copy">
          <div className="settings-row-title">{t("spend.appCap")}</div>
          <p>{status.appCap ? t(status.appCap.reached ? "spend.capReached" : "spend.capUsed", { used: formatCredits(status.appCap.spent), cap: formatCredits(status.appCap.cap.credits) }) : t("spend.appCapHint")}</p>
          {status.appCap && <CapBar ratio={status.appCap.ratio} label={t("spend.appCap")} />}
        </div>
        <CapSummary label={t("spend.appCap")} cap={status.settings.appCap} save={async (cap) => { await shell.change({ appCap: cap }); }} />
      </div>
    </SettingsSection>
    {view.roster.bots.length > 0 && <SettingsSection title={t("spend.byBot")}>
      {view.roster.bots.map((bot) => {
        const entry = status.bots[bot.id];
        if (!entry) return null;
        const line = entry.hold === "cap" ? t("spend.botAtCap") : entry.hold === "paused" ? t("hold.paused") : entry.hold === "all-paused" ? t("hold.allPaused") : entry.hold === "app-cap" ? t("hold.appCap") : null;
        return <div className="settings-row crew-shell-cap-row" data-bot="" key={bot.id}>
          <BotAvatar bot={bot} size={24} />
          <div className="settings-row-copy">
            <div className="settings-row-title">{bot.name}</div>
            <p>{t("spend.botLine", { today: formatCredits(entry.spend.today), month: formatCredits(entry.spend.month) })}{line && <span className="crew-shell-warn"> · {line}</span>}</p>
            {entry.cap && <CapBar ratio={entry.cap.ratio} label={t("spend.capOf", { name: bot.name })} />}
          </div>
          <CapSummary label={t("spend.capOf", { name: bot.name })} cap={entry.cap?.cap ?? null} save={(cap) => shell.setCap(bot.id, cap)} />
        </div>;
      })}
    </SettingsSection>}
    <section className="settings-group" aria-label={t("spend.runs")}>
      <div className="crew-shell-heading"><h4>{t("spend.runs")}</h4>
        <span className="crew-shell-actions">{exported && <span className="settings-value">{t("spend.exported")}</span>}
          {runs.length > 0 && <Button size="sm" variant="ghost" onClick={() => void shell.exportSpend().then((path) => setExported(path ? "yes" : ""), (error) => setProblem(problemOf(error)))}>{t("spend.export")}</Button>}</span>
      </div>
      {runs.length === 0 ? <EmptyState>{t("spend.noRuns")}</EmptyState>
        : <table className="crew-shell-table">
          <thead><tr><th>{t("spend.colBot")}</th><th>{t("spend.colWhen")}</th><th>{t("spend.colModel")}</th><th>{t("spend.colStatus")}</th><th className="num">{t("spend.colCredits")}</th></tr></thead>
          <tbody>{runs.map((run) => <tr key={run.runId} className="insights-run-row" onClick={() => setTraced(run)}>
            <td><button type="button" className="insights-row-link" aria-label={t("insights.openTrace", { name: botName(run.botId), when: formatTime(run.startedAt) })}
              onClick={(event) => { event.stopPropagation(); setTraced(run); }}>{botName(run.botId)}</button></td>
            <td>{formatTime(run.startedAt)}</td>
            <td className="crew-shell-model">{run.models[0] ? <ModelName id={run.models[0]} /> : ""}</td>
            <td>{t(`run.${run.status ?? "running"}`)}</td>
            <td className="num"><Credits credits={run.credits} unit={false} /></td>
          </tr>)}</tbody>
        </table>}
    </section>
    {traced && <TraceDialog run={traced} bots={view.roster.bots} close={() => setTraced(null)} />}
  </>;
}
