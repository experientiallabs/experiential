import { useEffect, useRef, useState, type PointerEvent } from "react";
import { ExternalLink, RotateCw, X } from "lucide-react";
import type { CrewChat } from "../../../../shared.js";
import type { CrewView } from "../../slots/types.js";
import { AppFrame } from "./AppFrame.js";
import { api, messageOf, openLocalApps, reloadApps } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const WIDTH_KEY = "crew.localapps.previewWidth";
const clampWidth = (value: number) => Math.round(Math.min(window.innerWidth * 0.75, Math.max(320, value)));
function savedWidth(): number {
  const saved = Number(localStorage.getItem(WIDTH_KEY));
  return clampWidth(Number.isFinite(saved) && saved > 0 ? saved : window.innerWidth * 0.42);
}

/**
 * A page of a chat's folder, live, in a panel beside the chat. It reads the file again on Reload;
 * the edge on the left resizes it (arrow keys too).
 */
export function PreviewPanel({ chat, path, view }: { chat: CrewChat; path: string; view: CrewView }) {
  const [url, setUrl] = useState<string | null>(null);
  const [problem, setProblem] = useState("");
  const [note, setNote] = useState("");
  const [width, setWidth] = useState(savedWidth);
  const [round, setRound] = useState(0);
  const panel = useRef<HTMLElement>(null);
  const t = useT();
  useEffect(() => {
    let live = true;
    setUrl(null); setProblem("");
    api.preview(chat, path).then((found) => { if (live) setUrl(found.url); }, (error) => { if (live) setProblem(messageOf(error)); });
    return () => { live = false; };
  }, [chat.kind, chat.id, path]);
  useEffect(() => { localStorage.setItem(WIDTH_KEY, String(width)); }, [width]);
  useEffect(() => {
    const key = (event: KeyboardEvent) => { if (event.key === "Escape" && !document.querySelector("dialog[open]")) openLocalApps(null); };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  function drag(event: PointerEvent<HTMLDivElement>) {
    const handle = event.currentTarget;
    handle.setPointerCapture(event.pointerId);
    const move = (next: globalThis.PointerEvent) => setWidth(clampWidth(window.innerWidth - next.clientX));
    const stop = () => { handle.removeEventListener("pointermove", move); handle.removeEventListener("pointerup", stop); panel.current?.removeAttribute("data-dragging"); };
    panel.current?.setAttribute("data-dragging", "");
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", stop);
  }
  async function save() {
    setNote("");
    try { const app = await api.save(chat, path); await reloadApps(); setNote(app.versions.length > 1 ? t("voice.apps.savedVersion", { version: app.versions.at(-1)!.n, name: app.name }) : t("voice.apps.savedAs", { name: app.name })); }
    catch (error) { setProblem(messageOf(error)); }
  }
  const name = path.split("/").at(-1) ?? path;
  return <aside ref={panel} className="localapp-preview" aria-label={t("voice.apps.previewOf", { name })} style={{ width }}>
    <div className="localapp-preview-edge" role="separator" aria-orientation="vertical" aria-label={t("voice.apps.resize")} aria-valuenow={width} tabIndex={0}
      onPointerDown={drag} onKeyDown={(event) => {
        if (event.key === "ArrowLeft") setWidth((value) => clampWidth(value + 24));
        if (event.key === "ArrowRight") setWidth((value) => clampWidth(value - 24));
      }} />
    <header>
      <span className="min-w-0 flex-1 truncate text-[13px] font-medium" title={path}>{name}</span>
      <button type="button" className="icon-button" aria-label={t("voice.apps.reload")} title={t("voice.apps.reload")} disabled={!url} onClick={() => setRound((value) => value + 1)}><RotateCw size={14} /></button>
      <button type="button" className="icon-button" aria-label={t("voice.apps.openBrowser")} title={t("voice.apps.openBrowser")} onClick={() => void api.openInBrowser(chat, path).catch((error) => setProblem(messageOf(error)))}><ExternalLink size={14} /></button>
      <button type="button" className="button" disabled={!url} onClick={() => void save()}>{t("voice.common.saveAsApp")}</button>
      <button type="button" className="icon-button" aria-label={t("voice.apps.closePreview")} onClick={() => openLocalApps(null)}><X size={16} /></button>
    </header>
    {(note || problem) && url && <p role={problem ? "alert" : "status"} className={`localapp-note${problem ? " text-danger" : ""}`}>{problem || note}</p>}
    {url ? <AppFrame key={round} src={url} title={t("voice.apps.previewOf", { name })} className="localapp-preview-frame" bridge={{ openLink: api.openLink, message: view.insert }} />
      : problem ? <div className="localapp-empty m-auto"><strong>{t("voice.apps.cannotShow")}</strong><span>{problem}</span></div>
      : <p className="m-auto text-xs text-muted">{t("voice.apps.loadingPreview")}</p>}
  </aside>;
}
