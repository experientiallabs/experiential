import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { ChevronLeft, ChevronRight, Copy, Download, FolderOpen, PanelRight, X } from "lucide-react";
import { useT } from "../../locales/use-locale.js";
import { openMediaBeside } from "../knowledge-slots/panes.js";
import { useModelName } from "../../../components/ModelPicker.js";
import type { CrewView } from "../../slots/types.js";
import { problemText, voiceApi } from "./api.js";
import { closeViewer, stepViewer, useMediaUrl, useViewer } from "./media-store.js";

const MIN_ZOOM = 1, MAX_ZOOM = 6;

/** The full view of a chat's pictures and clips: step through them, zoom and pan, copy or save. */
export function MediaViewer({ view }: { view: CrewView }) {
  const state = useViewer();
  const dialog = useRef<HTMLDialogElement>(null);
  const [zoom, setZoom] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [notice, setNotice] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const drag = useRef<{ x: number; y: number; from: { x: number; y: number } } | null>(null);
  const item = state ? state.items[state.index] : undefined;
  const { url, problem } = useMediaUrl(state?.conversationId ?? null, item?.path ?? "", retry);
  const modelName = useModelName();
  const t = useT();
  useEffect(() => {
    if (state && !dialog.current?.open) dialog.current?.showModal();
    if (!state && dialog.current?.open) dialog.current.close();
  }, [state]);
  useEffect(() => { setZoom(1); setOffset({ x: 0, y: 0 }); setNotice(null); }, [item?.path]);
  // The chat changing closes the viewer.
  useEffect(() => { if (state && state.conversationId !== view.conversationId) closeViewer(); }, [view.conversationId, state]);
  if (!state || !item) return <dialog ref={dialog} className="crew-viewer" aria-label={t("voice.viewer.label")} onClose={closeViewer} />;
  const conversationId = state.conversationId;
  const name = item.path.split("/").at(-1) ?? item.path;
  const setZoomTo = (next: number) => { const clamped = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, next)); setZoom(clamped); if (clamped === 1) setOffset({ x: 0, y: 0 }); };
  const report = (error: unknown) => setNotice(problemText(error));
  const pointerDown = (event: ReactPointerEvent) => {
    if (zoom === 1) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { x: event.clientX, y: event.clientY, from: offset };
  };
  const pointerMove = (event: ReactPointerEvent) => {
    const start = drag.current;
    if (start) setOffset({ x: start.from.x + event.clientX - start.x, y: start.from.y + event.clientY - start.y });
  };
  return <dialog ref={dialog} className="crew-viewer" aria-label={t("voice.viewer.named", { name })} onClose={closeViewer}
    onKeyDown={(event) => {
      if (event.key === "ArrowRight") { event.preventDefault(); stepViewer(1); }
      if (event.key === "ArrowLeft") { event.preventDefault(); stepViewer(-1); }
      if (item.kind === "image" && (event.key === "+" || event.key === "=")) setZoomTo(zoom * 1.25);
      if (item.kind === "image" && event.key === "-") setZoomTo(zoom / 1.25);
      if (item.kind === "image" && event.key === "0") setZoomTo(1);
    }}>
    <header className="crew-viewer-bar">
      <span className="min-w-0 truncate text-[13px] font-medium" title={item.path}>{name}</span>
      <span className="shrink-0 text-xs text-muted" title={item.model}>{modelName(item.model)}{item.size ? ` · ${item.size}` : ""}</span>
      {state.items.length > 1 && <span className="shrink-0 text-xs text-muted" aria-live="polite">{t("voice.viewer.position", { index: state.index + 1, total: state.items.length })}</span>}
      <span className="ml-auto flex shrink-0 items-center gap-1">
        {notice && <span role="status" className="mr-2 text-xs text-muted">{notice}</span>}
        {item.kind === "image" && <button type="button" className="icon-button" aria-label={t("voice.viewer.copyImage")} onClick={() => void voiceApi.copyImage(conversationId, item.path).then(() => setNotice(t("voice.viewer.copied")), () => setNotice(t("voice.viewer.copyFailed")))}><Copy size={16} /></button>}
        <button type="button" className="icon-button" aria-label={t("voice.common.download")} onClick={() => void voiceApi.saveMedia(conversationId, item.path).then((saved) => saved && setNotice(t("voice.viewer.downloaded")), report)}><Download size={16} /></button>
        <button type="button" className="icon-button" aria-label={t("voice.common.showInFolder")} onClick={() => void window.desktop.reveal(conversationId, item.path).catch(report)}><FolderOpen size={16} /></button>
        <button type="button" className="icon-button" aria-label={t("knowledge.media.showBeside")} title={t("knowledge.media.showBeside")}
          onClick={() => { closeViewer(); openMediaBeside(conversationId, item); }}><PanelRight size={16} /></button>
        <button type="button" className="icon-button" aria-label={t("voice.viewer.close")} onClick={closeViewer}><X size={18} /></button>
      </span>
    </header>
    <div className="crew-viewer-stage" onClick={(event) => { if (event.target === event.currentTarget) closeViewer(); }}
      onWheel={(event) => { if (item.kind === "image") setZoomTo(zoom * (event.deltaY < 0 ? 1.1 : 1 / 1.1)); }}>
      {state.items.length > 1 && <button type="button" className="crew-viewer-step" data-side="left" aria-label={t("voice.viewer.previous")} onClick={() => stepViewer(-1)}><ChevronLeft size={20} /></button>}
      {problem ? <p className="text-sm text-muted">{t("voice.viewer.failed")} <button type="button" className="underline" onClick={() => setRetry(retry + 1)}>{t("voice.common.retry")}</button></p>
        : !url ? <p className="text-sm text-muted">{t("voice.common.loadingName", { name })}</p>
          : item.kind === "video" ? <video key={url} src={url} controls autoPlay aria-label={t("voice.viewer.clip", { name })} />
            : <img src={url} alt={name} draggable={false} data-zoomed={zoom > 1 || undefined}
              style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${zoom})` }}
              onDoubleClick={() => setZoomTo(zoom > 1 ? 1 : 2)} onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={() => { drag.current = null; }} />}
      {state.items.length > 1 && <button type="button" className="crew-viewer-step" data-side="right" aria-label={t("voice.viewer.next")} onClick={() => stepViewer(1)}><ChevronRight size={20} /></button>}
      {zoom > 1 && <button type="button" className="crew-viewer-zoom" onClick={() => setZoomTo(1)}>{t("voice.viewer.zoom", { percent: Math.round(zoom * 100) })}</button>}
    </div>
  </dialog>;
}
