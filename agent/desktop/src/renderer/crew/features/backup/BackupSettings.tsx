import { useEffect, useState, type ReactNode } from "react";
import type { BackupApi, BackupStatus, BackupSummary } from "../../../../main/crew-features/backup.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";
import { messageOf } from "../share/ShareDialog.js";
import { bytes } from "./format.js";

const api = crewFeature<BackupApi>("backup");
const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;
const when = (at: number) => new Date(at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const names = (list: string[]) => list.length > 4 ? `${list.slice(0, 4).join(", ")} and ${list.length - 4} more` : list.join(", ");

function Row({ title, line, children }: { title: string; line?: string; children?: ReactNode }) {
  return <div className="settings-row">
    <div className="settings-row-copy"><span className="settings-row-title">{title}</span>{line && <p>{line}</p>}</div>
    {children && <div className="settings-row-control">{children}</div>}
  </div>;
}

/** Export with an optional password (asked twice). */
function ExportPanel({ status, close }: { status: BackupStatus; close: () => void }) {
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
    <strong>Backup saved.</strong>
    <p>{plural(saved.summary.bots.length, "bot")}, {plural(saved.summary.channels.length, "channel")}, {bytes(saved.summary.bytes)}. {saved.path}</p>
    <div className="backup-actions"><button type="button" className="button" onClick={close}>Done</button></div>
  </div>;
  return <form className="backup-panel" aria-label="Export full backup" onSubmit={(event) => { event.preventDefault(); if (!mismatch) void save(); }}>
    <div className="backup-fields">
      <label><span>Password (optional)</span><input type="password" autoComplete="new-password" autoFocus value={password} onChange={(event) => setPassword(event.target.value)} /></label>
      <label><span>Password again</span><input type="password" autoComplete="new-password" value={again} disabled={!password} onChange={(event) => setAgain(event.target.value)} /></label>
    </div>
    <p>Not included: {status.excludes.join(", ").toLowerCase()}. Without a password, anyone with the file can read your chats.</p>
    {password && mismatch && again && <p className="text-danger">The passwords differ.</p>}
    {problem && <p role="alert" className="text-danger">{problem}</p>}
    <div className="backup-actions">
      <button type="button" className="button" onClick={close}>Cancel</button>
      <button type="submit" className="button primary" disabled={busy || (Boolean(password) && mismatch)}>{busy ? "Saving…" : "Save backup…"}</button>
    </div>
  </form>;
}

/** Choose a file, unlock it, read what it holds, then stage it for the next start. */
function RestorePanel({ view, done, close }: { view: CrewView; done: (status: BackupStatus) => void; close: () => void }) {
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
  return <form className="backup-panel" aria-label="Restore a backup" onSubmit={(event) => { event.preventDefault(); if (file && !summary) void run(async () => setSummary(await api.checkBackup(file.token, password))); }}>
    {!file && !busy && <p>Choose a backup file to read it first. Nothing changes until you confirm.</p>}
    {file && !summary && file.encrypted && <>
      <p>{file.name} is protected. Enter its password.</p>
      <div className="backup-fields"><label><span>Password</span><input type="password" autoComplete="current-password" autoFocus value={password} onChange={(event) => setPassword(event.target.value)} /></label></div>
    </>}
    {busy && <p role="status">Checking every file in the backup…</p>}
    {summary && <div className="backup-summary">
      <strong>{file?.name}</strong>
      <p>Saved {when(summary.createdAt)} by version {summary.appVersion}.</p>
      <p>{plural(summary.bots.length, "bot")}{summary.bots.length ? `: ${names(summary.bots)}` : ""}.</p>
      <p>{plural(summary.channels.length, "channel")}{summary.channels.length ? `: ${names(summary.channels.map((name) => `#${name}`))}` : ""}.</p>
      <p>{plural(summary.conversations, "conversation")}, {plural(summary.files, "file")}, {bytes(summary.bytes)}.</p>
      {current.bots.length + current.channels.length > 0 && <p className="backup-warning">This replaces your {plural(current.bots.length, "bot")} and {plural(current.channels.length, "channel")}, with their chats and skills. Sign-in and connected apps stay.</p>}
    </div>}
    {problem && <p role="alert" className="text-danger">{problem}</p>}
    <div className="backup-actions">
      <button type="button" className="button" onClick={close}>Cancel</button>
      {!summary && <button type="button" className="button" disabled={busy} onClick={() => void choose()}>{file ? "Choose another…" : "Choose file…"}</button>}
      {file && !summary && file.encrypted && <button type="submit" className="button primary" disabled={busy || !password}>Unlock</button>}
      {summary && file && <button type="button" className="button primary" disabled={busy} onClick={() => void run(async () => done(await api.stageRestore(file.token)))}>Replace on restart</button>}
    </div>
  </form>;
}

/** Settings → Backup: export the whole Crew profile, restore one, and what a restart will do. */
export function BackupSettings({ view }: { view: CrewView }) {
  const [status, setStatus] = useState<BackupStatus | null>(null);
  const [panel, setPanel] = useState<"export" | "restore" | null>(null);
  const [problem, setProblem] = useState("");
  const load = () => { void api.status().then(setStatus, (error) => setProblem(messageOf(error))); };
  useEffect(load, []);
  const act = (action: () => Promise<unknown>) => void action().then(load, (error) => setProblem(messageOf(error)));
  if (!status) return problem ? <p role="alert" className="text-xs text-danger">{problem}</p> : null;
  return <div className="flex flex-col gap-8">
    {status.outcome && <section className="settings-group" aria-label="Last restore">
      <div className="settings-card"><Row title={status.outcome.ok ? "Backup restored" : "The backup was not restored"}
        line={status.outcome.ok ? `${plural(status.outcome.bots ?? 0, "bot")} and ${plural(status.outcome.channels ?? 0, "channel")} came back, ${when(status.outcome.at)}.` : status.outcome.message}>
        <button type="button" className="button" onClick={() => act(() => api.dismissOutcome())}>Dismiss</button>
      </Row></div>
    </section>}
    {status.pending && <section className="settings-group" aria-label="Restore waiting">
      <div className="settings-card backup-pending"><Row title="A restore waits for a restart"
        line={`Restart to replace this profile with the backup of ${when(status.pending.summary.createdAt)} (${plural(status.pending.summary.bots.length, "bot")}). Your current profile is kept until it succeeds.`}>
        <button type="button" className="button" onClick={() => act(() => api.cancelRestore())}>Cancel restore</button>
        <button type="button" className="button primary" onClick={() => act(() => api.restart())}>Restart now</button>
      </Row></div>
    </section>}
    <section className="settings-group" aria-label="Backup">
      <div className="settings-card">
        <Row title="Export full backup" line="Every bot and channel with its chats, skills and files, in one file you can protect with a password.">
          {panel !== "export" && <button type="button" className="button" onClick={() => setPanel("export")}>Export…</button>}
        </Row>
        {panel === "export" && <ExportPanel status={status} close={() => setPanel(null)} />}
        <Row title="Restore a backup" line="Replaces your whole Crew profile after a restart. The file is checked before anything changes.">
          {panel !== "restore" && <button type="button" className="button" disabled={Boolean(status.pending)} onClick={() => setPanel("restore")}>Choose file…</button>}
        </Row>
        {panel === "restore" && <RestorePanel view={view} close={() => setPanel(null)} done={(next) => { setStatus(next); setPanel(null); }} />}
      </div>
      <p className="mt-2 text-xs text-muted">A backup keeps chats. To share bots without their chats, use a template in Sharing.</p>
    </section>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
