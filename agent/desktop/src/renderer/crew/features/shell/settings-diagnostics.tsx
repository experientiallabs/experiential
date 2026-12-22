import { useEffect, useState } from "react";
import type { AboutInfo } from "../../../../shared.js";
import type { LogEntry } from "../../../../main/crew-features/shell/index.js";
import type { BugReport } from "../../../../main/crew-features/shell/reports.js";
import { Button, EmptyState, SettingsRow, SettingsSection as SettingsGroup } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";
import { useCrewFeatureEvent } from "../../view.js";
import { formatTime, problemOf, shell, SHELL } from "./api.js";

/** Versions, a bug-report file without message text, and the app's recent events. */
export function DiagnosticsSettings() {
  const t = useT();
  const [about, setAbout] = useState<AboutInfo | null>(null);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [problem, setProblem] = useState("");
  const [note, setNote] = useState("");
  const [reports, setReports] = useState<BugReport[]>([]);
  const load = () => { void shell.log().then(setLog, () => {}); void shell.bugReports().then(setReports, () => {}); };
  useEffect(() => { void window.desktop.about().then(setAbout, () => {}); load(); }, []);
  useCrewFeatureEvent(SHELL, "changed", load);
  const act = (action: () => Promise<unknown>, done: (value: unknown) => string) => { setProblem(""); setNote(""); void action().then((value) => setNote(done(value)), (error) => setProblem(problemOf(error))); };
  return <>
    <SettingsGroup>
      <SettingsRow title={t("diagnostics.version")}><span className="settings-value">{about ? `${about.version} · Electron ${about.electron} · ${about.platform}` : ""}</span></SettingsRow>
      <SettingsRow title={t("diagnostics.report")} description={t("diagnostics.reportHint")}>
        <Button onClick={() => act(() => shell.copyDiagnostics(), () => t("diagnostics.copied"))}>{t("diagnostics.copy")}</Button>
        <Button onClick={() => act(() => shell.exportDiagnostics(), (path) => path ? t("diagnostics.saved") : "")}>{t("diagnostics.export")}</Button>
      </SettingsRow>
      <SettingsRow title={t("diagnostics.data")} description={t("diagnostics.dataHint")}>
        <Button onClick={() => act(() => shell.openDataFolder(), () => "")}>{t("diagnostics.openFolder")}</Button>
      </SettingsRow>
    </SettingsGroup>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    {note && <p role="status" className="settings-lede">{note}</p>}
    {/* Reports a bot saved (report_bug): kept here, sent nowhere. */}
    {reports.length > 0 && <section className="settings-group" aria-label={t("roster.reports.title")}>
      <h4>{t("roster.reports.title")}</h4>
      <p className="crew-shell-hint">{t("roster.reports.hint")}</p>
      <ul className="crew-history-rows">{reports.map((report) => <li key={report.name}>
        <span className="min-w-0 flex-1 truncate">{report.name}</span>
        <span className="crew-shell-hint">{formatTime(report.at)}</span>
        <Button size="sm" variant="ghost" aria-label={t("roster.reports.show", { name: report.name })} onClick={() => act(() => shell.revealBugReport(report.name), () => "")}>{t("roster.reports.showShort")}</Button>
      </li>)}</ul>
    </section>}
    <section className="settings-group" aria-label={t("diagnostics.log")}>
      <div className="crew-shell-heading"><h4>{t("diagnostics.log")}</h4>
        {log.length > 0 && <Button size="sm" variant="ghost" onClick={() => void shell.clearLog()}>{t("notifications.clear")}</Button>}
      </div>
      {log.length === 0 ? <EmptyState>{t("diagnostics.logEmpty")}</EmptyState>
        : <ol className="crew-shell-log">{[...log].reverse().slice(0, 150).map((entry, index) => <li key={`${entry.at}-${index}`} data-level={entry.level}>
          <time dateTime={new Date(entry.at).toISOString()}>{formatTime(entry.at)}</time><span className="crew-shell-log-source">{entry.source}</span><span>{entry.message}</span>
        </li>)}</ol>}
    </section>
  </>;
}
