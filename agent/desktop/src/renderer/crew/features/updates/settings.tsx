import { useState } from "react";
import type { ReleaseNote, UpdateStatus } from "../../../../main/crew-features/updates/types.js";
import { Markdown } from "../../../components/Markdown.js";
import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { currentLocale, useT } from "../../locales/use-locale.js";
import { formatTime } from "../shell/api.js";
import { SwitchRow } from "../shell/controls.js";
import { act, problemOf, updates, useUpdateStatus } from "./api.js";
import { releaseDate, stateLine } from "./describe.js";

/** A release's notes, or a short line when it has none. */
export function Notes({ release }: { release: ReleaseNote }) {
  const t = useT();
  return release.body.trim() ? <div className="crew-updates-notes"><Markdown content={release.body} /></div> : <p className="crew-updates-muted">{t("updates.noNotes")}</p>;
}

/** Settings, Updates: version and state, the actions, the two switches, the notes and earlier releases. */
export function UpdatesSettings() {
  const t = useT();
  const status = useUpdateStatus();
  const [problem, setProblem] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  if (!status) return null;
  const run = (action: () => Promise<UpdateStatus>) => { setProblem(""); void act(action).catch((error) => setProblem(problemOf(error))); };
  const { phase, latest, kind } = status;
  const busy = phase === "checking" || phase === "downloading" || phase === "installing";
  const line = stateLine(status, t);
  const failed = phase === "error";
  const retry = () => run(async () => {
    const back = await updates.dismissProblem();
    if (status.problem?.stage === "check") return updates.check();
    if (status.problem?.stage === "install") return updates.install();
    return back.phase === "available" ? updates.download() : back;
  });
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsGroup>
      <SettingsRow title={t("updates.version")} description={status.lastCheck ? t("updates.lastCheck", { time: formatTime(status.lastCheck) }) : undefined}>
        <span className="settings-value">{status.current}</span>
        <button type="button" className="button" disabled={busy || !kind} onClick={() => run(() => updates.check())}>{t("updates.checkNow")}</button>
      </SettingsRow>
      <SettingsRow title={t("updates.status")} description={<span role={failed ? "alert" : "status"} className="crew-updates-state" data-failed={failed || undefined}>
        {line}{failed && status.problem?.detail ? ` (${status.problem.detail})` : ""}</span>}>
        {phase === "downloading" && status.progress !== null && <span className="crew-updates-bar" role="progressbar" aria-label={t("updates.progress")} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.floor(status.progress * 100)}>
          <i style={{ width: `${Math.max(2, Math.floor(status.progress * 100))}%` }} /></span>}
        {phase === "available" && <button type="button" className="button primary crew-updates-primary" onClick={() => run(() => updates.download())}>{t("updates.download")}</button>}
        {phase === "ready" && <button type="button" className="button primary crew-updates-primary" onClick={() => run(() => updates.install())}>{kind === "appimage" ? t("updates.restart") : t("updates.install")}</button>}
        {failed && <button type="button" className="button" onClick={retry}>{t("updates.tryAgain")}</button>}
      </SettingsRow>
      <SwitchRow title={t("updates.auto")} description={t("updates.autoHint")} checked={status.prefs.auto} disabled={!kind} onChange={(auto) => run(() => updates.setPrefs({ auto }))} />
      <SwitchRow title={t("updates.idleInstall")} description={kind === "appimage" ? t("updates.idleInstallHint") : t("updates.idleInstallUnavailable")}
        checked={status.prefs.idleInstall && kind === "appimage"} disabled={kind !== "appimage"} onChange={(idleInstall) => run(() => updates.setPrefs({ idleInstall }))} />
      <SettingsRow title={t("updates.whatsNewIn", { version: status.current })}>
        <button type="button" className="button" onClick={() => run(() => updates.openWhatsNew())}>{t("updates.whatsNewOpen")}</button>
      </SettingsRow>
    </SettingsGroup>
    {latest && <SettingsGroup title={t("updates.notesFor", { version: latest.version })}>
      <div className="crew-updates-block"><Notes release={latest} /></div>
    </SettingsGroup>}
    <section className="settings-group" aria-label={t("updates.past")}>
      <h4>{t("updates.past")}</h4>
      {status.past.length === 0 ? <p className="settings-empty">{t("updates.pastEmpty")}</p>
        : <ol className="crew-updates-past">{status.past.map((release) => {
          const expanded = open === release.version;
          return <li key={release.version}>
            <button type="button" className="crew-updates-past-row" aria-expanded={expanded} aria-label={t("updates.showNotes", { version: release.version })} onClick={() => setOpen(expanded ? null : release.version)}>
              <strong>{release.version}</strong><span>{releaseDate(release.publishedAt, currentLocale())}</span>
            </button>
            {expanded && <div className="crew-updates-past-notes"><Notes release={release} /></div>}
          </li>;
        })}</ol>}
    </section>
  </>;
}
