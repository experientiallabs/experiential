import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Check, Copy, MoreHorizontal, X } from "lucide-react";
import { Button, ConfirmDialog, Dialog, IconButton, Menu, Select, StatusDot, Switch, useMenu, useToast, type MenuEntry } from "../../ui/index.js";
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
  return <div className="sandbox-progress" role="status" title={progress.label}>
    <span className="min-w-0 flex-1 truncate">{progress.of ? t("computer.desktop.preparingStep", { step: progress.step ?? 0, of: progress.of }) : t("computer.desktop.preparingNow")}</span>
    {share !== null && <span className="sandbox-progress-bar" aria-hidden="true"><span style={{ width: `${share}%` }} /></span>}
  </div>;
}

/** The command that builds the desktop image, for people who want to run it themselves: in a dialog, with Copy. */
function CommandDialog({ command, close }: { command: string; close: () => void }) {
  const t = useT();
  const toast = useToast();
  return <Dialog title={t("browser.screen.desktop.showCommand")} onClose={close} width="wide"
    footer={<><Button onClick={close}>{t("browser.close")}</Button>
      <Button variant="primary" icon={<Copy size={14} />} onClick={() => void window.desktop.copyText(command).then(() => { toast.push(t("computer.copied")); close(); }, () => {})}>{t("computer.copy")}</Button></>}>
    <pre className="sandbox-command">{command}</pre>
  </Dialog>;
}

type Step = { id: string; title: string; done: boolean; line?: string; action?: ReactNode };
/** The one-time setup as a checklist: runtime, image, desktop, running. One action per step. */
function SetupSteps({ overview, building, status, botName, onCreate, onStart, report }: {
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
      action: runtime ? undefined : <button type="button" className="button sm" disabled={checking} onClick={() => { setChecking(true); void desktopApi.checkAgain().catch((error: Error) => report(error.message)).finally(() => setChecking(false)); }}>{checking ? t("browser.screen.desktop.checking") : t("browser.screen.desktop.checkAgain")}</button> },
    { id: "image", title: overview.imageBuilt ? t("browser.screen.desktop.imageReady") : t("browser.screen.desktop.prepareImage"), done: overview.imageBuilt,
      line: overview.imageBuilt ? undefined : t("browser.screen.desktop.imageLine"),
      action: !runtime || overview.imageBuilt ? undefined : <>
        <button type="button" className="button sm primary" disabled={busy} onClick={() => void desktopApi.prepareImage().catch((error: Error) => report(error.message))}>{building ? t("browser.screen.desktop.preparing") : t("browser.screen.desktop.prepare")}</button>
        <button type="button" className="screen-link" aria-haspopup="dialog" onClick={() => void desktopApi.buildCommand().then(setCommand, () => {})}>{t("browser.screen.desktop.showCommand")}</button>
      </> },
    { id: "create", title: botName ? t("browser.screen.desktop.createNamed", { name: botName }) : t("browser.screen.desktop.createAny"), done: created,
      line: botName || created ? undefined : t("browser.screen.desktop.createLine"),
      action: onCreate && runtime && !created ? <button type="button" className="button sm primary" disabled={busy} onClick={onCreate}>{t("browser.screen.desktop.create")}</button> : undefined },
    { id: "start", title: t("browser.screen.desktop.startDesktop"), done: running,
      action: onStart && created && !running && status?.state === "stopped" ? <button type="button" className="button sm primary" disabled={busy} onClick={onStart}>{t("browser.screen.desktop.start")}</button> : undefined },
  ];
  const next = steps.findIndex((step) => !step.done);
  return <section className="sandbox-steps" aria-label={t("browser.screen.desktop.setup")}>
    <ol>{steps.map((step, index) => <li key={step.id} className="sandbox-step" data-done={step.done || undefined} data-next={index === next || undefined} aria-label={step.done ? t("browser.screen.desktop.stepDone", { title: step.title }) : step.title}>
      <span className="sandbox-step-mark" aria-hidden="true">{step.done ? <Check size={14} strokeWidth={2.25} /> : index + 1}</span>
      <span className="min-w-0 flex-1"><span className="sandbox-step-title block text-[13px]">{step.title}</span>{index === next && step.line && <span className="block text-meta leading-4 text-muted">{step.line}</span>}
        {index === next && step.action && <span className="sandbox-step-actions">{step.action}</span>}</span>
    </li>)}</ol>
    {building && <Progress progress={building} />}
    {command && <CommandDialog command={command} close={() => setCommand(null)} />}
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
  const menu = useMenu();
  const toast = useToast();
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

  if (!status || !overview) return <p className="screen-note">{problem ? t("computer.desktop.failed") : overviewProblem ? t("computer.desktop.failed") : t("browser.screen.desktop.checkingRuntime")}</p>;
  const setupDone = !!status.runtime && status.imageBuilt && status.state !== "not-created";
  const transient = status.progress !== null || busy;
  const running = status.state === "running";
  const canStart = status.state === "stopped" || status.state === "needs-attention";
  const details = [`${status.runtime?.name ?? ""} ${status.runtime?.version ?? ""}`.trim(), status.image, status.baseImage, status.container].filter(Boolean).join("\n");
  const openFolder = () => void desktopApi.openFolder(botId).catch((error: Error) => setProblem(error.message));
  const entries: MenuEntry[] = [
    ...(running ? [{ id: "stop", label: t("browser.screen.desktop.stop"), disabled: transient, run: () => void act("stop") }] : []),
    { id: "replace", label: `${t("browser.screen.desktop.replace")}...`, disabled: transient, run: () => setConfirming("replace") },
    { id: "folder", label: t("browser.screen.desktop.openFolder"), run: openFolder },
    { id: "details", label: t("computer.copyDetails"), run: () => void window.desktop.copyText(details).then(() => toast.push(t("computer.copied")), () => {}) },
    { kind: "separator", id: "sep" },
    { id: "delete", label: `${t("browser.screen.desktop.delete")}...`, danger: true, disabled: transient, run: () => setConfirming("remove") },
  ];
  return <section aria-label={t("browser.screen.desktop.label")} className="sandbox-panel">
    {(!setupDone || !status.runtime) && <SetupSteps overview={overview} building={building} status={status} botName={botName}
      onCreate={() => void act("create")} onStart={() => void act("start")} report={setProblem} />}
    {status.progress && setupDone && <Progress progress={status.progress} />}
    {setupDone && <>
      <div className="sandbox-state">
        <StatusDot status={running ? "on" : status.state === "needs-attention" || status.state === "not-managed" ? "error" : "off"}>
          <span className="text-ink">{stateWord(status.state, status.inUse)}</span>
          {status.isolation === "shared" && <span>· {t("browser.screen.desktop.sharedByAll")}</span>}
        </StatusDot>
      </div>
      {status.note && !running && <p className="screen-note">{status.note}</p>}
      <label className="screen-switch-row">
        <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{t("computer.desktop.keepRunning", { name: botName })}</span><span className="block truncate text-[12px] text-muted">{t("computer.desktop.keepRunningLine")}</span></span>
        <Switch checked={status.keepRunning} label={t("computer.desktop.keepRunning", { name: botName })}
          onChange={(event) => void desktopApi.setKeepRunning(botId, event.target.checked).then(setStatus, (error: Error) => setProblem(error.message))} />
      </label>
      {status.problems.map((line) => <p key={line} className="screen-problem" role="alert">{line}</p>)}
      <Thumbnail botId={botId} botName={botName} live={running && status.ready} open={() => void open()} />
      <div className="screen-toolbar">
        {running && <Button size="sm" variant="primary" disabled={transient || !status.ready} aria-label={t("browser.screen.desktop.openLive", { name: botName })} onClick={() => void open()}>{t("browser.screen.desktop.openDesktop")}</Button>}
        {running && <Button size="sm" disabled={transient || !status.ready} onClick={() => void open(true)}>{t("browser.screen.desktop.watch")}</Button>}
        {canStart && <Button size="sm" variant="primary" disabled={transient} onClick={() => void act("start")}>{t("browser.screen.desktop.startPrivate")}</Button>}
        <span className="flex-1" />
        <IconButton label={t("computer.desktop.more", { name: botName })} icon={<MoreHorizontal size={16} />} aria-haspopup="menu" aria-expanded={menu.anchor !== null} onClick={(event) => menu.toggle(event.currentTarget)} />
        {menu.anchor && <Menu label={t("computer.desktop.more", { name: botName })} anchor={menu.anchor} close={menu.close} align="end" entries={entries} />}
      </div>
      {confirming && <ConfirmDialog answer={(yes) => { const action = confirming; setConfirming(null); if (yes) void act(action); }}
        request={{ title: confirming === "replace" ? (status.key === "shared" ? t("browser.screen.desktop.replaceShared") : t("browser.screen.desktop.replaceOwn", { name: botName })) : t("browser.screen.desktop.deleteOwn"),
          body: confirming === "replace" ? t("browser.screen.desktop.replaceLine") : t("browser.screen.desktop.deleteLine"),
          action: confirming === "replace" ? t("browser.screen.desktop.replace") : t("browser.screen.desktop.delete"), danger: true }} />}
      <SharedFolders status={status} botId={botId} report={setProblem} />
      <p className="sandbox-safety">{(() => {
        // The sentence around the link comes whole from the pack; the link sits where {folder} is.
        const [before, after = ""] = t("browser.screen.desktop.safety").split("{folder}");
        return <>{before}<button type="button" className="screen-link" title={status.folder} onClick={openFolder}>{t("browser.screen.desktop.itsFolder")}</button>{after}</>;
      })()}</p>
    </>}
    {problem && <p role="alert" className="screen-problem">{problem}</p>}
  </section>;
}

/** A long path with its middle left out, so both the start and the folder's own name show. */
export function middlePath(path: string, max = 36): string {
  if (path.length <= max) return path;
  const keep = max - 3;
  return `${path.slice(0, Math.ceil(keep / 2))}...${path.slice(path.length - Math.floor(keep / 2))}`;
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
        <span className="min-w-0 flex-1 truncate" title={folder.path}>{middlePath(folder.path)}</span>
        <Select variant="chip" label={t("browser.screen.folders.access", { path: folder.path })} value={folder.readOnly ? "ro" : "rw"} onChange={(value) => change(desktopApi.setFolderAccess(botId, folder.path, value === "ro"))}
          options={[{ value: "ro" as const, label: t("browser.screen.folders.readOnly") }, { value: "rw" as const, label: t("browser.screen.folders.readWrite") }]} />
        <IconButton size={24} label={t("browser.screen.folders.stop", { path: folder.path })} icon={<X size={14} />} onClick={() => change(desktopApi.removeFolder(botId, folder.path))} />
      </li>)}
    </ul>}
    {!status.foldersApplied && <p className="screen-note">{t("browser.screen.folders.apply")}</p>}
  </section>;
}

const SETTING_UP = new Set(["building", "creating", "starting", "restarting"]);
/**
 * In a bot's chat while its private desktop is being made or started: one quiet line, "Setting up
 * Nova's desktop", until the desktop answers. Nothing once it runs.
 */
export function DesktopSettingUp({ botId, botName }: { botId: string; botName: string }) {
  const t = useT();
  const [status, setStatus] = useState<DesktopStatus | null>(null);
  const load = useCallback(() => void desktopApi.status(botId).then(setStatus, () => setStatus(null)), [botId]);
  useEffect(() => { setStatus(null); load(); }, [load]);
  useCrewFeatureEvent(SANDBOX_DESKTOP, "status", load);
  useCrewFeatureEvent(SANDBOX_DESKTOP, "progress", load);
  if (!status || !(SETTING_UP.has(status.state) || (status.state === "running" && !status.ready) || status.progress)) return null;
  return <div className="sandbox-setting-up" role="status"><StatusDot status="working">{t("computer.desktop.settingUp", { name: botName })}</StatusDot></div>;
}
