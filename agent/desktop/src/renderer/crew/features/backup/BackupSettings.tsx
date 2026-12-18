import { useEffect, useState, type ReactNode } from "react";
import type { BackupApi, BackupStatus, BackupSummary } from "../../../../main/crew-features/backup.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { messageOf } from "../share/ShareDialog.js";
import { bytes } from "./format.js";
import { t, useT } from "../../locales/use-locale.js";

const api = crewFeature<BackupApi>("backup");
const bots = (count: number) => t("sharing.count.bot", { count });
const channels = (count: number) => t("sharing.count.channel", { count });
const when = (at: number) => new Date(at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const names = (list: string[]) => list.length > 4 ? t("sharing.backup.more", { list: list.slice(0, 4).join(", "), count: list.length - 4 }) : list.join(", ");
/** "3 bots." or "3 bots: a, b, c." */
const counted = (what: string, list: string[]) => list.length ? t("sharing.backup.listed", { what, names: names(list) }) : t("sharing.backup.counted", { what });

function Row({ title, line, children }: { title: string; line?: string; children?: ReactNode }) {
  return <div className="settings-row">
    <div className="settings-row-copy"><span className="settings-row-title">{title}</span>{line && <p>{line}</p>}</div>
    {children && <div className="settings-row-control">{children}</div>}
  </div>;
}

/** Export with an optional password (asked twice). */
function ExportPanel({ status, close }: { status: BackupStatus; close: () => void }) {
  const t = useT();
  const [password, setPassword] = useState("");
  const [again, setAgain] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [saved, setSaved] = useState<{ path: string; summary: BackupSummary } | null>(null);
  const mismatch = password !== again;
  async function save() {
    setBusy(true); setProblem("");
    try { const result = await api.exportBackup(password || null); if (result) setSaved(result); }
    catch (error) { setProblem(messageOf(error)); }
    finally { setBusy(false); }
  }
  if (saved) return <div className="backup-panel" role="status">
    <strong>{t("sharing.backup.saved")}</strong>
    <p>{t("sharing.backup.savedLine", { bots: bots(saved.summary.bots.length), channels: channels(saved.summary.channels.length), size: bytes(saved.summary.bytes), path: saved.path })}</p>
    <div className="backup-actions"><button type="button" className="button" onClick={close}>{t("sharing.done")}</button></div>
  </div>;
  return <form className="backup-panel" aria-label={t("sharing.backup.export")} onSubmit={(event) => { event.preventDefault(); if (!mismatch) void save(); }}>
    <div className="backup-fields">
      <label><span>{t("sharing.backup.passwordOptional")}</span><input type="password" autoComplete="new-password" autoFocus value={password} onChange={(event) => setPassword(event.target.value)} /></label>
      <label><span>{t("sharing.backup.passwordAgain")}</span><input type="password" autoComplete="new-password" value={again} disabled={!password} onChange={(event) => setAgain(event.target.value)} /></label>
    </div>
    <p>{t("sharing.backup.notIncluded", { list: status.excludes.join(", ").toLowerCase() })}</p>
    {password && mismatch && again && <p className="text-danger">{t("sharing.backup.differ")}</p>}
    {problem && <p role="alert" className="text-danger">{problem}</p>}
    <div className="backup-actions">
      <button type="button" className="button" onClick={close}>{t("common.cancel")}</button>
      <button type="submit" className="button primary" disabled={busy || (Boolean(password) && mismatch)}>{busy ? t("sharing.backup.saving") : t("sharing.backup.save")}</button>
    </div>
  </form>;
}

/** Choose a file, unlock it, read what it holds, then stage it for the next start. */
function RestorePanel({ view, done, close }: { view: CrewView; done: (status: BackupStatus) => void; close: () => void }) {
  const t = useT();
  const [file, setFile] = useState<{ token: string; name: string; encrypted: boolean } | null>(null);
  const [password, setPassword] = useState("");
  const [summary, setSummary] = useState<BackupSummary | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const run = async (action: () => Promise<void>) => {
    setBusy(true); setProblem("");
    try { await action(); } catch (error) { setProblem(messageOf(error)); } finally { setBusy(false); }
  };
  const choose = () => run(async () => {
    const chosen = await api.chooseBackup();
    if (!chosen) return;
    setFile(chosen); setSummary(null); setPassword("");
    if (!chosen.encrypted) setSummary(await api.checkBackup(chosen.token, null));
  });
  useEffect(() => { void choose(); }, []);
  const current = view.roster;
  return <form className="backup-panel" aria-label={t("sharing.backup.restore")} onSubmit={(event) => { event.preventDefault(); if (file && !summary) void run(async () => setSummary(await api.checkBackup(file.token, password))); }}>
    {!file && !busy && <p>{t("sharing.backup.chooseLine")}</p>}
    {file && !summary && file.encrypted && <>
      <p>{t("sharing.backup.protected", { name: file.name })}</p>
      <div className="backup-fields"><label><span>{t("sharing.backup.password")}</span><input type="password" autoComplete="current-password" autoFocus value={password} onChange={(event) => setPassword(event.target.value)} /></label></div>
    </>}
    {busy && <p role="status">{t("sharing.backup.checking")}</p>}
    {summary && <div className="backup-summary">
      <strong>{file?.name}</strong>
      <p>{t("sharing.backup.savedAt", { when: when(summary.createdAt), version: summary.appVersion })}</p>
      <p>{counted(bots(summary.bots.length), summary.bots)}</p>
      <p>{counted(channels(summary.channels.length), summary.channels.map((name) => `#${name}`))}</p>
      <p>{t("sharing.backup.contents", { conversations: t("sharing.count.conversation", { count: summary.conversations }), files: t("sharing.count.file", { count: summary.files }), size: bytes(summary.bytes) })}</p>
      {current.bots.length + current.channels.length > 0 && <p className="backup-warning">{t("sharing.backup.replaces", { bots: bots(current.bots.length), channels: channels(current.channels.length) })}</p>}
    </div>}
    {problem && <p role="alert" className="text-danger">{problem}</p>}
    <div className="backup-actions">
      <button type="button" className="button" onClick={close}>{t("common.cancel")}</button>
      {!summary && <button type="button" className="button" disabled={busy} onClick={() => void choose()}>{file ? t("sharing.backup.another") : t("sharing.chooseFile")}</button>}
      {file && !summary && file.encrypted && <button type="submit" className="button primary" disabled={busy || !password}>{t("sharing.backup.unlock")}</button>}
      {summary && file && <button type="button" className="button primary" disabled={busy} onClick={() => void run(async () => done(await api.stageRestore(file.token)))}>{t("sharing.backup.replace")}</button>}
    </div>
  </form>;
}

/** Settings → Backup: export the whole Crew profile, restore one, and what a restart will do. */
export function BackupSettings({ view }: { view: CrewView }) {
  const t = useT();
  const [status, setStatus] = useState<BackupStatus | null>(null);
  const [panel, setPanel] = useState<"export" | "restore" | null>(null);
  const [problem, setProblem] = useState("");
  const load = () => { void api.status().then(setStatus, (error) => setProblem(messageOf(error))); };
  useEffect(load, []);
  const act = (action: () => Promise<unknown>) => void action().then(load, (error) => setProblem(messageOf(error)));
  if (!status) return problem ? <p role="alert" className="text-xs text-danger">{problem}</p> : null;
  return <div className="flex flex-col gap-8">
    {status.outcome && <section className="settings-group" aria-label={t("sharing.backup.last")}>
      <div className="settings-card"><Row title={status.outcome.ok ? t("sharing.backup.restored") : t("sharing.backup.failed")}
        line={status.outcome.ok ? t("sharing.backup.cameBack", { bots: bots(status.outcome.bots ?? 0), channels: channels(status.outcome.channels ?? 0), when: when(status.outcome.at) }) : status.outcome.message}>
        <button type="button" className="button" onClick={() => act(() => api.dismissOutcome())}>{t("sharing.backup.dismiss")}</button>
      </Row></div>
    </section>}
    {status.pending && <section className="settings-group" aria-label={t("sharing.backup.waitingLabel")}>
      <div className="settings-card backup-pending"><Row title={t("sharing.backup.waiting")}
        line={t("sharing.backup.waitingLine", { when: when(status.pending.summary.createdAt), bots: bots(status.pending.summary.bots.length) })}>
        <button type="button" className="button" onClick={() => act(() => api.cancelRestore())}>{t("sharing.backup.cancelRestore")}</button>
        <button type="button" className="button primary" onClick={() => act(() => api.restart())}>{t("sharing.backup.restart")}</button>
      </Row></div>
    </section>}
    <section className="settings-group" aria-label={t("sharing.backup.section")}>
      <div className="settings-card">
        <Row title={t("sharing.backup.export")} line={t("sharing.backup.exportLine")}>
          {panel !== "export" && <button type="button" className="button" onClick={() => setPanel("export")}>{t("sharing.exportAction")}</button>}
        </Row>
        {panel === "export" && <ExportPanel status={status} close={() => setPanel(null)} />}
        <Row title={t("sharing.backup.restore")} line={t("sharing.backup.restoreLine")}>
          {panel !== "restore" && <button type="button" className="button" disabled={Boolean(status.pending)} onClick={() => setPanel("restore")}>{t("sharing.chooseFile")}</button>}
        </Row>
        {panel === "restore" && <RestorePanel view={view} close={() => setPanel(null)} done={(next) => { setStatus(next); setPanel(null); }} />}
      </div>
      <p className="mt-2 text-xs text-muted">{t("sharing.backup.note")}</p>
    </section>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
