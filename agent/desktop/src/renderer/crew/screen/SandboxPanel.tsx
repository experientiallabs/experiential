import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Check, FolderOpen, X } from "lucide-react";
import type { DesktopAction, DesktopOverview, DesktopProgress, DesktopState, DesktopStatus, SandboxDesktopApi } from "../../../main/crew/computer/desktop-api.js";
import { t, useT } from "../locales/use-locale.js";
import { crewFeature, useCrewFeatureEvent } from "../view.js";

export const SANDBOX_DESKTOP = "sandbox-desktop";
export const desktopApi = crewFeature<SandboxDesktopApi>(SANDBOX_DESKTOP);

const desktopStateKeys: Record<DesktopState, string> = {
  "not-created": "browser.screen.desktop.notCreated", building: "browser.screen.desktop.building", creating: "browser.screen.desktop.creating", starting: "browser.screen.desktop.starting",
  running: "browser.screen.desktop.running", stopping: "browser.screen.desktop.stopping", stopped: "browser.screen.desktop.stopped", restarting: "browser.screen.desktop.restarting",
  removing: "browser.screen.desktop.removing", paused: "browser.screen.desktop.paused", "needs-attention": "browser.screen.desktop.needsAttention", "not-managed": "browser.screen.desktop.notManaged",
};
/** A desktop's state in a word or two, in the window's language. */
export const stateWord = (state: DesktopState, inUse: boolean) => state === "running" && inUse ? t("browser.screen.desktop.inUse") : t(desktopStateKeys[state]);

/** The feature's overview (runtime, image, settings, desktops), kept fresh from host events. */
export function useDesktopOverview(): { overview: DesktopOverview | null; problem: string; reload: () => Promise<void>; setOverview: (next: DesktopOverview) => void; building: DesktopProgress | null } {
  const [overview, setOverview] = useState<DesktopOverview | null>(null);
  const [problem, setProblem] = useState("");
  const [building, setBuilding] = useState<DesktopProgress | null>(null);
  const reload = useCallback(async () => {
    try { const next = await desktopApi.overview(); setOverview(next); setBuilding(next.building); setProblem(""); } catch (error) { setProblem((error as Error).message); }
  }, []);
  useEffect(() => { void reload(); }, [reload]);
  useCrewFeatureEvent(SANDBOX_DESKTOP, "overview", () => void reload());
  useCrewFeatureEvent(SANDBOX_DESKTOP, "progress", (payload) => {
    const { key, progress } = payload as { key: string; progress: DesktopProgress | null };
    if (key === "image") setBuilding(progress);
  });
  return { overview, problem, reload, setOverview, building };
}

function Progress({ progress }: { progress: DesktopProgress }) {
  const t = useT();
  const share = progress.of ? Math.max(4, Math.round(100 * (progress.step ?? 0) / progress.of)) : null;
  return <div className="sandbox-progress" role="status">
    <span className="min-w-0 flex-1 truncate">{progress.of ? t("browser.screen.desktop.progress", { step: progress.step ?? 0, of: progress.of, label: progress.label }) : progress.label}</span>
    {share !== null && <span className="sandbox-progress-bar" aria-hidden="true"><span style={{ width: `${share}%` }} /></span>}
  </div>;
}

type Step = { id: string; title: string; done: boolean; line?: string; action?: ReactNode };
/** The one-time setup as a checklist: runtime, image, desktop, running. One action per step. */
export function SetupSteps({ overview, building, status, botName, onCreate, onStart, report }: {
  overview: DesktopOverview; building: DesktopProgress | null; status?: DesktopStatus | null; botName?: string;
  onCreate?: () => void; onStart?: () => void; report: (problem: string) => void;
}) {
  const t = useT();
  const [command, setCommand] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const runtime = overview.runtime;
  const created = status ? status.state !== "not-created" : overview.rows.some((row) => row.managed);
  const running = status ? status.state === "running" : overview.rows.some((row) => row.managed && row.state === "running");
  const busy = !!building || (status?.progress != null);
  const steps: Step[] = [
    { id: "runtime", title: runtime ? t("browser.screen.desktop.runtimeRunning", { runtime: runtime.name === "podman" ? "Podman" : "Docker" }) : t("browser.screen.desktop.openApp"), done: !!runtime,
      line: runtime ? undefined : t("browser.screen.desktop.runtimeLine"),
      action: runtime ? undefined : <button type="button" className="button" disabled={checking} onClick={() => { setChecking(true); void desktopApi.checkAgain().catch((error: Error) => report(error.message)).finally(() => setChecking(false)); }}>{checking ? t("browser.screen.desktop.checking") : t("browser.screen.desktop.checkAgain")}</button> },
    { id: "image", title: overview.imageBuilt ? t("browser.screen.desktop.imageReady") : t("browser.screen.desktop.prepareImage"), done: overview.imageBuilt,
      line: overview.imageBuilt ? undefined : t("browser.screen.desktop.imageLine"),
      action: !runtime || overview.imageBuilt ? undefined : <>
        <button type="button" className="button" disabled={busy} onClick={() => void desktopApi.prepareImage().catch((error: Error) => report(error.message))}>{building ? t("browser.screen.desktop.preparing") : t("browser.screen.desktop.prepare")}</button>
        <button type="button" className="screen-link" aria-expanded={command !== null} onClick={() => void desktopApi.buildCommand().then((text) => setCommand((current) => current ? null : text))}>{t("browser.screen.desktop.showCommand")}</button>
      </> },
    { id: "create", title: botName ? t("browser.screen.desktop.createNamed", { name: botName }) : t("browser.screen.desktop.createAny"), done: created,
      line: botName || created ? undefined : t("browser.screen.desktop.createLine"),
      action: onCreate && runtime && !created ? <button type="button" className="button primary" disabled={busy} onClick={onCreate}>{t("browser.screen.desktop.create")}</button> : undefined },
    { id: "start", title: t("browser.screen.desktop.startDesktop"), done: running,
      action: onStart && created && !running && status?.state === "stopped" ? <button type="button" className="button" disabled={busy} onClick={onStart}>{t("browser.screen.desktop.start")}</button> : undefined },
  ];
  const next = steps.findIndex((step) => !step.done);
  return <section className="sandbox-steps" aria-label={t("browser.screen.desktop.setup")}>
    <ol>{steps.map((step, index) => <li key={step.id} className="sandbox-step" data-done={step.done || undefined} data-next={index === next || undefined} aria-label={step.done ? t("browser.screen.desktop.stepDone", { title: step.title }) : step.title}>
      <span className="sandbox-step-mark" aria-hidden="true">{step.done ? <Check size={12} strokeWidth={2.5} /> : index + 1}</span>
      <span className="min-w-0 flex-1"><span className="block text-[13px]">{step.title}</span>{index === next && step.line && <span className="block text-[11px] leading-4 text-muted">{step.line}</span>}
        {index === next && step.action && <span className="sandbox-step-actions">{step.action}</span>}</span>
    </li>)}</ol>
    {building && <Progress progress={building} />}
    {command && <code className="sandbox-command">{command}</code>}
  </section>;
}

/** A small live picture of the desktop, refreshed while it runs; clicking opens the viewer window. */
function Thumbnail({ botId, botName, live, open }: { botId: string; botName: string; live: boolean; open: () => void }) {
  const t = useT();
  const [picture, setPicture] = useState<{ dataUrl: string; hash: string } | null>(null);
  const hash = useRef<string | null>(null);
  useEffect(() => {
    if (!live) { setPicture(null); hash.current = null; return; }
    let alive = true;
    const tick = async () => {
      if (document.hidden) return;
      const next = await desktopApi.thumbnail(botId, hash.current).catch(() => null);
      if (alive && next) { hash.current = next.hash; setPicture(next); }
    };
    void tick();
    const timer = setInterval(() => void tick(), 2000);
    return () => { alive = false; clearInterval(timer); };
  }, [botId, live]);
  return <div className="screen-frame sandbox-thumb">
    {picture ? <button type="button" className="screen-frame-open" tabIndex={-1} title={t("browser.screen.desktop.openWindow")} onClick={open}><img src={picture.dataUrl} alt={t("browser.screen.desktop.alt", { name: botName })} /></button>
      : <span className="screen-frame-empty">{live ? t("browser.screen.desktop.connecting") : t("browser.screen.desktop.isStopped")}</span>}
  </div>;
}

type Confirming = "replace" | "remove" | null;

/** The bot's private desktop in its Screen tab: setup, state, the live picture, the viewer, folders. */
export function SandboxPanel({ botId, botName }: { botId: string; botName: string }) {
  const t = useT();
  const { overview, problem: overviewProblem, building } = useDesktopOverview();
  const [status, setStatus] = useState<DesktopStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [confirming, setConfirming] = useState<Confirming>(null);
  const load = useCallback(() => void desktopApi.status(botId).then(setStatus, (error: Error) => setProblem(error.message)), [botId]);
  useEffect(() => { setStatus(null); load(); }, [load]);
  useCrewFeatureEvent(SANDBOX_DESKTOP, "status", (payload) => { if (!status || (payload as { key: string }).key === status.key) load(); });
  useCrewFeatureEvent(SANDBOX_DESKTOP, "overview", load);
  useCrewFeatureEvent(SANDBOX_DESKTOP, "progress", (payload) => {
    const { key, progress } = payload as { key: string; progress: DesktopProgress | null };
    if (status && key === status.key) setStatus((current) => current && { ...current, progress });
  });

  async function run(work: () => Promise<unknown>) {
    setBusy(true); setProblem(""); setConfirming(null);
    try { await work(); } catch (error) { setProblem((error as Error).message); } finally { setBusy(false); load(); }
  }
  const act = (action: DesktopAction) => run(async () => setStatus(await desktopApi.act(botId, action)));
  const open = (watchOnly = false) => run(() => desktopApi.openViewer(botId, watchOnly));

  if (!status || !overview) return <p className="screen-note">{problem || overviewProblem || t("browser.screen.desktop.checkingRuntime")}</p>;
  const setupDone = !!status.runtime && status.imageBuilt && status.state !== "not-created";
  const transient = status.progress !== null || busy;
  const running = status.state === "running";
  return <section aria-label={t("browser.screen.desktop.label")} className="sandbox-panel">
    {(!setupDone || !status.runtime) && <SetupSteps overview={overview} building={building} status={status} botName={botName}
      onCreate={() => void act("create")} onStart={() => void act("start")} report={setProblem} />}
    {status.progress && setupDone && <Progress progress={status.progress} />}
    {setupDone && <>
      <div className="sandbox-state">
        <span className="sandbox-dot" data-state={status.state} aria-hidden="true" />
        <strong>{stateWord(status.state, status.inUse)}</strong>
        {status.isolation === "shared" && <span className="text-muted">{t("browser.screen.desktop.sharedByAll")}</span>}
        <span className="flex-1" />
        <button type="button" className="icon-button" aria-label={t("browser.screen.desktop.openFolder")} title={t("browser.screen.desktop.openFolder")} onClick={() => void desktopApi.openFolder(botId).catch((error: Error) => setProblem(error.message))}><FolderOpen size={14} /></button>
      </div>
      {status.note && !running && <p className="screen-note">{status.note}</p>}
      {status.problems.map((line) => <p key={line} className="screen-problem" role="alert">{line}</p>)}
      <Thumbnail botId={botId} botName={botName} live={running && status.ready} open={() => void open()} />
      {confirming ? <div className="sandbox-confirm" role="group" aria-label={confirming === "replace" ? t("browser.screen.desktop.confirmReplace") : t("browser.screen.desktop.confirmDelete")}>
        <span className="min-w-0 flex-1 text-xs">{confirming === "replace" ? t("browser.screen.desktop.replaceLine") : t("browser.screen.desktop.deleteLine")}</span>
        <button type="button" className="button" onClick={() => setConfirming(null)}>{t("common.cancel")}</button>
        <button type="button" className="button" data-danger={confirming === "remove" || undefined} onClick={() => void act(confirming)}>{confirming === "replace" ? t("browser.screen.desktop.replace") : t("browser.screen.desktop.delete")}</button>
      </div> : <div className="screen-actions">
        {running && <button type="button" className="button primary" disabled={transient || !status.ready} aria-label={t("browser.screen.desktop.openLive", { name: botName })} onClick={() => void open()}>{t("browser.screen.desktop.openDesktop")}</button>}
        {running && <button type="button" className="button" disabled={transient || !status.ready} onClick={() => void open(true)}>{t("browser.screen.desktop.watch")}</button>}
        {(status.state === "stopped" || status.state === "needs-attention") && <button type="button" className="button primary" disabled={transient} onClick={() => void act("start")}>{t("browser.screen.desktop.startPrivate")}</button>}
        {running && <button type="button" className="button" disabled={transient} onClick={() => void act("stop")}>{t("browser.screen.desktop.stop")}</button>}
        <button type="button" className="button" disabled={transient} aria-label={status.key === "shared" ? t("browser.screen.desktop.replaceShared") : t("browser.screen.desktop.replaceOwn", { name: botName })} onClick={() => setConfirming("replace")}>{t("browser.screen.desktop.replace")}</button>
        <button type="button" className="button" data-danger disabled={transient} aria-label={t("browser.screen.desktop.deleteOwn")} onClick={() => setConfirming("remove")}>{t("browser.screen.desktop.delete")}</button>
      </div>}
      <SharedFolders status={status} botId={botId} report={setProblem} />
      <p className="sandbox-safety">{(() => {
        // The sentence around the link comes whole from the pack; the link sits where {folder} is.
        const [before, after = ""] = t("browser.screen.desktop.safety").split("{folder}");
        return <>{before}<button type="button" className="screen-link" title={status.folder} onClick={() => void desktopApi.openFolder(botId).catch((error: Error) => setProblem(error.message))}>{t("browser.screen.desktop.itsFolder")}</button>{after}</>;
      })()}</p>
      <dl className="sandbox-facts">
        <div className="screen-kv"><dt>{t("browser.screen.desktop.runtime")}</dt><dd>{status.runtime?.name} {status.runtime?.version}</dd></div>
        <div className="screen-kv"><dt>{t("browser.screen.desktop.image")}</dt><dd className="font-mono">{status.image}</dd></div>
        <div className="screen-kv"><dt>{t("browser.screen.desktop.base")}</dt><dd className="font-mono">{status.baseImage}</dd></div>
      </dl>
    </>}
    {problem && <p role="alert" className="screen-problem">{problem}</p>}
  </section>;
}

/** Folders of this Mac shared into the desktop at /shared/<name>, read only unless allowed. */
function SharedFolders({ status, botId, report }: { status: DesktopStatus; botId: string; report: (problem: string) => void }) {
  const t = useT();
  const change = (work: Promise<unknown>) => void work.catch((error: Error) => report(error.message));
  return <section className="sandbox-folders" aria-label={t("browser.screen.folders.title")}>
    <div className="sandbox-folders-head">
      <h4>{t("browser.screen.folders.title")}</h4>
      <button type="button" className="screen-link" onClick={() => change(desktopApi.addFolder(botId, true))}>{t("browser.screen.folders.share")}</button>
    </div>
    {status.folders.length === 0 ? <p className="screen-note">{t("browser.screen.folders.none")}</p> : <ul>
      {status.folders.map((folder) => <li key={folder.path} className="sandbox-folder">
        <span className="min-w-0 flex-1 truncate font-mono text-[11px]" title={folder.path}>{folder.path}</span>
        <select className="sandbox-select" aria-label={t("browser.screen.folders.access", { path: folder.path })} value={folder.readOnly ? "ro" : "rw"} onChange={(event) => change(desktopApi.setFolderAccess(botId, folder.path, event.target.value === "ro"))}>
          <option value="ro">{t("browser.screen.folders.readOnly")}</option><option value="rw">{t("browser.screen.folders.readWrite")}</option>
        </select>
        <button type="button" className="icon-button" aria-label={t("browser.screen.folders.stop", { path: folder.path })} onClick={() => change(desktopApi.removeFolder(botId, folder.path))}><X size={14} /></button>
      </li>)}
    </ul>}
    {!status.foldersApplied && <p className="screen-note">{t("browser.screen.folders.apply")}</p>}
  </section>;
}
