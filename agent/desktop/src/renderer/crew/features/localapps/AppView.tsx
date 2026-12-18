import { useEffect, useRef, useState } from "react";
import { ArrowLeft, Check, ChevronDown, ExternalLink, X } from "lucide-react";
import type { LocalAppCard } from "../../../../main/crew-features/localapps.js";
import type { CrewView } from "../../slots/types.js";
import { openShare } from "../share/store.js";
import { AppFrame } from "./AppFrame.js";
import { AppMark, byLine } from "./SavedApps.js";
import { api, messageOf, openLocalApps, reloadApps, useSavedApps, versionUrl } from "./store.js";

const when = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });

/** Newest follows each version the bot makes; choosing an older one keeps showing it. */
function Versions({ app, report }: { app: LocalAppCard; report: (problem: string) => void }) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (event: MouseEvent) => { if (!box.current?.contains(event.target as Node)) setOpen(false); };
    window.addEventListener("mousedown", away);
    return () => window.removeEventListener("mousedown", away);
  }, [open]);
  async function choose(n: number | null) {
    setOpen(false);
    try { await api.keep(app.id, n); await reloadApps(); } catch (error) { report(messageOf(error)); }
  }
  const label = app.kept === null ? "Newest" : `Version ${app.kept}`;
  return <div ref={box} className="relative" onKeyDown={(event) => { if (event.key === "Escape" && open) { event.stopPropagation(); event.preventDefault(); setOpen(false); } }}>
    <button type="button" className="button" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>{label}<ChevronDown size={13} /></button>
    {open && <div role="menu" aria-label="Versions" className="localapp-versions">
      <button type="button" role="menuitemradio" aria-checked={app.kept === null} onClick={() => void choose(null)}>
        <span className="flex-1"><strong>Newest</strong><span>Shows each new version the bot makes</span></span>{app.kept === null && <Check size={14} />}
      </button>
      <hr />
      {[...app.versions].reverse().map((version) => <button type="button" role="menuitemradio" key={version.n} aria-checked={app.kept === version.n} onClick={() => void choose(version.n)}>
        <span className="flex-1"><strong>Version {version.n}</strong><span>{app.kept === version.n ? "Kept" : when.format(version.createdAt)}</span></span>
        {app.kept === version.n && <Check size={14} />}
      </button>)}
    </div>}
  </div>;
}

/** One saved app over the whole window: its page, who built it, its versions and where it came from. */
export function AppView({ id, view }: { id: string; view: CrewView }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const { list, loaded } = useSavedApps();
  const [problem, setProblem] = useState("");
  const app = list.find((entry) => entry.id === id);
  useEffect(() => { if (!dialog.current?.open) dialog.current?.showModal(); }, []);
  const back = () => { openLocalApps(null); openShare({ kind: "apps" }); };
  return <dialog ref={dialog} className="localapp-view" aria-label={app?.name ?? "App"} onClose={() => openLocalApps(null)}>
    <header>
      <button type="button" className="button" onClick={back}><ArrowLeft size={14} />Back to apps</button>
      {app && <>
        <AppMark app={app} size={28} />
        <span className="min-w-0"><strong className="block truncate text-[14px] font-semibold">{app.name}</strong><span className="block truncate text-[11px] text-muted">{byLine(app)}</span></span>
        <span className="ml-auto flex items-center gap-2">
          <Versions app={app} report={setProblem} />
          {app.chatExists && <button type="button" className="button" onClick={() => { dialog.current?.close(); view.select(app.chat); }}>Go to chat</button>}
          <button type="button" className="button" onClick={() => void api.open(app.id).catch((error) => setProblem(messageOf(error)))}><ExternalLink size={13} />Own window</button>
        </span>
      </>}
      <button type="button" className={`icon-button${app ? "" : " ml-auto"}`} aria-label="Close" onClick={() => dialog.current?.close()}><X size={16} /></button>
    </header>
    {(problem || (app && !app.chatExists)) && <p role={problem ? "alert" : "note"} className={`localapp-note${problem ? " text-danger" : ""}`}>
      {problem || `The chat with ${app!.chatName} was removed. The app and its versions are kept.`}</p>}
    {app ? <AppFrame key={`${app.id}-${app.shown}`} src={versionUrl(app, app.shown)} title={app.name} className="localapp-view-frame" bridge={{ openLink: api.openLink }} />
      : <div className="localapp-empty m-auto"><strong>{loaded ? "This app was removed" : "Loading app..."}</strong>{loaded && <span>It may have been removed from another window.</span>}</div>}
  </dialog>;
}
