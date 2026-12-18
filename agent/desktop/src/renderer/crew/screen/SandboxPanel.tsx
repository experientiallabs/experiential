import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Check, FolderOpen, X } from "lucide-react";
import type { DesktopAction, DesktopOverview, DesktopProgress, DesktopState, DesktopStatus, SandboxDesktopApi } from "../../../main/crew/computer/desktop-api.js";
import { crewFeature, useCrewFeatureEvent } from "../view.js";

export const SANDBOX_DESKTOP = "sandbox-desktop";
export const desktopApi = crewFeature<SandboxDesktopApi>(SANDBOX_DESKTOP);

export const desktopStateWords: Record<DesktopState, string> = {
  "not-created": "Not created", building: "Preparing image", creating: "Creating", starting: "Starting", running: "Running", stopping: "Stopping",
  stopped: "Stopped", restarting: "Restarting", removing: "Removing", paused: "Paused", "needs-attention": "Needs attention", "not-managed": "Not managed",
};
export const stateWord = (state: DesktopState, inUse: boolean) => state === "running" && inUse ? "In use" : desktopStateWords[state];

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
  const share = progress.of ? Math.max(4, Math.round(100 * (progress.step ?? 0) / progress.of)) : null;
  return <div className="sandbox-progress" role="status">
    <span className="min-w-0 flex-1 truncate">{progress.of ? `Step ${progress.step} of ${progress.of} · ` : ""}{progress.label}</span>
    {share !== null && <span className="sandbox-progress-bar" aria-hidden="true"><span style={{ width: `${share}%` }} /></span>}
  </div>;
}

type Step = { id: string; title: string; done: boolean; line?: string; action?: ReactNode };
/** The one-time setup as a checklist: runtime, image, desktop, running. One action per step. */
export function SetupSteps({ overview, building, status, botName, onCreate, onStart, report }: {
  overview: DesktopOverview; building: DesktopProgress | null; status?: DesktopStatus | null; botName?: string;
  onCreate?: () => void; onStart?: () => void; report: (problem: string) => void;
}) {
  const [command, setCommand] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const runtime = overview.runtime;
  const created = status ? status.state !== "not-created" : overview.rows.some((row) => row.managed);
  const running = status ? status.state === "running" : overview.rows.some((row) => row.managed && row.state === "running");
  const busy = !!building || (status?.progress != null);
  const steps: Step[] = [
    { id: "runtime", title: runtime ? `${runtime.name === "podman" ? "Podman" : "Docker"} is running` : "Open a container app", done: !!runtime,
      line: runtime ? undefined : "No container app is running. Open Docker, Podman or Apple's container, then check again.",
      action: runtime ? undefined : <button type="button" className="button" disabled={checking} onClick={() => { setChecking(true); void desktopApi.checkAgain().catch((error: Error) => report(error.message)).finally(() => setChecking(false)); }}>{checking ? "Checking..." : "Check again"}</button> },
    { id: "image", title: overview.imageBuilt ? "Desktop image is ready" : "Prepare the desktop image", done: overview.imageBuilt,
      line: overview.imageBuilt ? undefined : "A one-time download and build.",
      action: !runtime || overview.imageBuilt ? undefined : <>
        <button type="button" className="button" disabled={busy} onClick={() => void desktopApi.prepareImage().catch((error: Error) => report(error.message))}>{building ? "Preparing..." : "Prepare desktop"}</button>
        <button type="button" className="screen-link" aria-expanded={command !== null} onClick={() => void desktopApi.buildCommand().then((text) => setCommand((current) => current ? null : text))}>Show command</button>
      </> },
    { id: "create", title: botName ? `Create ${botName}'s private desktop` : "Create a private desktop", done: created,
      line: botName || created ? undefined : "From each bot's Screen tab.",
      action: onCreate && runtime && !created ? <button type="button" className="button primary" disabled={busy} onClick={onCreate}>Create</button> : undefined },
    { id: "start", title: "Start the desktop", done: running,
      action: onStart && created && !running && status?.state === "stopped" ? <button type="button" className="button" disabled={busy} onClick={onStart}>Start</button> : undefined },
  ];
  const next = steps.findIndex((step) => !step.done);
  return <section className="sandbox-steps" aria-label="Set up the private desktop">
    <ol>{steps.map((step, index) => <li key={step.id} className="sandbox-step" data-done={step.done || undefined} data-next={index === next || undefined} aria-label={`${step.title}${step.done ? ", done" : ""}`}>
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
    {picture ? <button type="button" className="screen-frame-open" tabIndex={-1} title="Open in a window" onClick={open}><img src={picture.dataUrl} alt={`${botName}'s private desktop`} /></button>
      : <span className="screen-frame-empty">{live ? "Connecting..." : "The desktop is stopped."}</span>}
  </div>;
}

type Confirming = "replace" | "remove" | null;

/** The bot's private desktop in its Screen tab: setup, state, the live picture, the viewer, folders. */
export function SandboxPanel({ botId, botName }: { botId: string; botName: string }) {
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

  if (!status || !overview) return <p className="screen-note">{problem || overviewProblem || "Checking for a container app..."}</p>;
  const setupDone = !!status.runtime && status.imageBuilt && status.state !== "not-created";
  const transient = status.progress !== null || busy;
  const running = status.state === "running";
  const who = status.key === "shared" ? "every bot's" : `${botName}'s`;
  return <section aria-label="Private desktop" className="sandbox-panel">
    {(!setupDone || !status.runtime) && <SetupSteps overview={overview} building={building} status={status} botName={botName}
      onCreate={() => void act("create")} onStart={() => void act("start")} report={setProblem} />}
    {status.progress && setupDone && <Progress progress={status.progress} />}
    {setupDone && <>
      <div className="sandbox-state">
        <span className="sandbox-dot" data-state={status.state} aria-hidden="true" />
        <strong>{stateWord(status.state, status.inUse)}</strong>
        {status.isolation === "shared" && <span className="text-muted">Shared by every bot</span>}
        <span className="flex-1" />
        <button type="button" className="icon-button" aria-label="Open the desktop's folder" title="Open the desktop's folder" onClick={() => void desktopApi.openFolder(botId).catch((error: Error) => setProblem(error.message))}><FolderOpen size={14} /></button>
      </div>
      {status.note && !running && <p className="screen-note">{status.note}</p>}
      {status.problems.map((line) => <p key={line} className="screen-problem" role="alert">{line}</p>)}
      <Thumbnail botId={botId} botName={botName} live={running && status.ready} open={() => void open()} />
      {confirming ? <div className="sandbox-confirm" role="group" aria-label={confirming === "replace" ? "Confirm replace" : "Confirm delete"}>
        <span className="min-w-0 flex-1 text-xs">{confirming === "replace" ? "Files and website sign-ins stay; everything else is new." : "Files stay in the folder; website sign-ins are deleted."}</span>
        <button type="button" className="button" onClick={() => setConfirming(null)}>Cancel</button>
        <button type="button" className="button" data-danger={confirming === "remove" || undefined} onClick={() => void act(confirming)}>{confirming === "replace" ? "Replace" : "Delete"}</button>
      </div> : <div className="screen-actions">
        {running && <button type="button" className="button primary" disabled={transient || !status.ready} aria-label={`Open ${botName}'s live desktop`} onClick={() => void open()}>Open desktop</button>}
        {running && <button type="button" className="button" disabled={transient || !status.ready} onClick={() => void open(true)}>Watch</button>}
        {(status.state === "stopped" || status.state === "needs-attention") && <button type="button" className="button primary" disabled={transient} onClick={() => void act("start")}>Start the private desktop</button>}
        {running && <button type="button" className="button" disabled={transient} onClick={() => void act("stop")}>Stop</button>}
        <button type="button" className="button" disabled={transient} aria-label={`Replace ${who} private desktop`} onClick={() => setConfirming("replace")}>Replace</button>
        <button type="button" className="button" data-danger disabled={transient} aria-label="Delete this bot's private desktop" onClick={() => setConfirming("remove")}>Delete</button>
      </div>}
      <SharedFolders status={status} botId={botId} report={setProblem} />
      <p className="sandbox-safety">Files in <button type="button" className="screen-link" title={status.folder} onClick={() => void desktopApi.openFolder(botId).catch((error: Error) => setProblem(error.message))}>its folder</button> (/work) survive replacing it; everything else is disposable.</p>
      <dl className="sandbox-facts">
        <div className="screen-kv"><dt>Runtime</dt><dd>{status.runtime?.name} {status.runtime?.version}</dd></div>
        <div className="screen-kv"><dt>Image</dt><dd className="font-mono">{status.image}</dd></div>
        <div className="screen-kv"><dt>Base</dt><dd className="font-mono">{status.baseImage}</dd></div>
      </dl>
    </>}
    {problem && <p role="alert" className="screen-problem">{problem}</p>}
  </section>;
}

/** Folders of this Mac shared into the desktop at /shared/<name>, read only unless allowed. */
function SharedFolders({ status, botId, report }: { status: DesktopStatus; botId: string; report: (problem: string) => void }) {
  const change = (work: Promise<unknown>) => void work.catch((error: Error) => report(error.message));
  return <section className="sandbox-folders" aria-label="Shared folders">
    <div className="sandbox-folders-head">
      <h4>Shared folders</h4>
      <button type="button" className="screen-link" onClick={() => change(desktopApi.addFolder(botId, true))}>Share a folder</button>
    </div>
    {status.folders.length === 0 ? <p className="screen-note">Only its own folder, at /work.</p> : <ul>
      {status.folders.map((folder) => <li key={folder.path} className="sandbox-folder">
        <span className="min-w-0 flex-1 truncate font-mono text-[11px]" title={folder.path}>{folder.path}</span>
        <select className="sandbox-select" aria-label={`Access to ${folder.path}`} value={folder.readOnly ? "ro" : "rw"} onChange={(event) => change(desktopApi.setFolderAccess(botId, folder.path, event.target.value === "ro"))}>
          <option value="ro">Read only</option><option value="rw">Read and write</option>
        </select>
        <button type="button" className="icon-button" aria-label={`Stop sharing ${folder.path}`} onClick={() => change(desktopApi.removeFolder(botId, folder.path))}><X size={14} /></button>
      </li>)}
    </ul>}
    {!status.foldersApplied && <p className="screen-note">Replace to apply</p>}
  </section>;
}
