import { useId, useState } from "react";
import { ChevronRight } from "lucide-react";
import type { ReleaseNote, UpdateStatus } from "../../../../main/crew-features/updates/types.js";
import { Markdown } from "../../../components/Markdown.js";
import { Button, Dialog, SettingsRow, SettingsSection, Switch } from "../../../ui/index.js";
import { currentLocale, useT } from "../../locales/use-locale.js";
import { formatTime } from "../shell/api.js";
import { act, problemOf, updates, useUpdateStatus } from "./api.js";
import { releaseDate, stateLine } from "./describe.js";

/** A release's notes, or a short line when it has none. */
export function Notes({ release }: { release: ReleaseNote }) {
  const t = useT();
  return release.body.trim() ? <div className="crew-updates-notes"><Markdown content={release.body} /></div> : <p className="crew-updates-muted">{t("updates.noNotes")}</p>;
}

/** Settings, Updates: version and state, the actions, the two switches, and one Release notes row. */
export function UpdatesSettings() {
  const t = useT();
  const status = useUpdateStatus();
  const [problem, setProblem] = useState("");
  const [notesOpen, setNotesOpen] = useState(false);
  const autoId = useId(), idleId = useId();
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
    <SettingsSection>
      <SettingsRow title={t("updates.version")} description={status.lastCheck ? t("updates.lastCheck", { time: formatTime(status.lastCheck) }) : undefined}>
        <span className="settings-value">{status.current}</span>
        <Button disabled={busy || !kind} onClick={() => run(() => updates.check())}>{t("updates.checkNow")}</Button>
      </SettingsRow>
      <SettingsRow title={t("updates.status")} description={<span role={failed ? "alert" : "status"} className="crew-updates-state" data-failed={failed || undefined}>
        {line}{failed && status.problem?.detail ? ` (${status.problem.detail})` : ""}</span>}>
        {phase === "downloading" && status.progress !== null && <span className="crew-updates-bar" role="progressbar" aria-label={t("updates.progress")} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.floor(status.progress * 100)}>
          <i style={{ width: `${Math.max(2, Math.floor(status.progress * 100))}%` }} /></span>}
        {phase === "available" && <Button variant="primary" onClick={() => run(() => updates.download())}>{t("updates.download")}</Button>}
        {phase === "ready" && <Button variant="primary" onClick={() => run(() => updates.install())}>{kind === "appimage" ? t("updates.restart") : t("updates.install")}</Button>}
        {failed && <Button onClick={retry}>{t("updates.tryAgain")}</Button>}
      </SettingsRow>
      <SettingsRow title={t("updates.auto")} description={t("updates.autoHint")} controlId={autoId}>
        <Switch id={autoId} checked={status.prefs.auto} disabled={!kind} onChange={(event) => run(() => updates.setPrefs({ auto: event.target.checked }))} />
      </SettingsRow>
      <SettingsRow title={t("updates.idleInstall")} description={kind === "appimage" ? t("updates.idleInstallHint") : t("updates.idleInstallUnavailable")} controlId={idleId}>
        <Switch id={idleId} checked={status.prefs.idleInstall && kind === "appimage"} disabled={kind !== "appimage"} onChange={(event) => run(() => updates.setPrefs({ idleInstall: event.target.checked }))} />
      </SettingsRow>
      <SettingsRow title={t("shellui.updates.releaseNotes")}>
        <Button onClick={() => setNotesOpen(true)}>{t("updates.whatsNewOpen")}</Button>
      </SettingsRow>
    </SettingsSection>
    {latest && (phase === "available" || phase === "downloading" || phase === "ready") && <SettingsSection title={t("updates.notesFor", { version: latest.version })}>
      <div className="crew-updates-block"><Notes release={latest} /></div>
    </SettingsSection>}
    {notesOpen && <ReleaseNotes status={status} onClose={() => setNotesOpen(false)} />}
  </>;
}

/** Every release we know of, newest first, in one dialog: the running version open, the rest one click away. */
export function ReleaseNotes({ status, onClose }: { status: UpdateStatus; onClose(): void }) {
  const t = useT();
  const releases = [...status.latest && !status.past.some((release) => release.version === status.latest!.version) ? [status.latest] : [], ...status.past];
  const [open, setOpen] = useState<string | null>(releases.find((release) => release.version === status.current)?.version ?? releases[0]?.version ?? null);
  return <Dialog title={t("shellui.updates.releaseNotes")} width="wide" onClose={onClose}>
    {releases.length === 0 ? <p className="settings-empty">{t("updates.pastEmpty")}</p>
      : <ol className="crew-updates-past">{releases.map((release) => {
        const expanded = open === release.version;
        return <li key={release.version}>
          <button type="button" className="crew-updates-past-row" aria-expanded={expanded} aria-label={t("updates.showNotes", { version: release.version })} onClick={() => setOpen(expanded ? null : release.version)}>
            <ChevronRight size={14} aria-hidden className="crew-updates-chevron" /><strong>{release.version}</strong><span>{releaseDate(release.publishedAt, currentLocale())}</span>
          </button>
          {expanded && <div className="crew-updates-past-notes"><Notes release={release} /></div>}
        </li>;
      })}</ol>}
  </Dialog>;
}
