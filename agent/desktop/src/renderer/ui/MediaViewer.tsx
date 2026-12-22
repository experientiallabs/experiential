import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, Download, X, ZoomIn, ZoomOut } from "lucide-react";
import { useUiText } from "./text.js";

export interface MediaItem { kind: "image" | "video"; src: string; title: string; meta?: string; thumb?: string; alt?: string }

/** The index after a step, wrapping at both ends. */
export function stepIndex(index: number, step: number, count: number): number {
  return count ? (index + step + count) % count : 0;
}
/** A picture's zoom steps: fit, then up to four times. */
export const ZOOMS = [1, 1.5, 2, 3, 4] as const;
const nextZoom = (zoom: number, step: 1 | -1) => ZOOMS[Math.max(0, Math.min(ZOOMS.length - 1, ZOOMS.findIndex((value) => value >= zoom) + step))] ?? 1;

/**
 * The one viewer for pictures, clips and screenshots: a dark scrim in both themes, the media fit to the
 * window, the title (a prompt or a step label, never a raw file name or URL) with one muted meta line,
 * prev/next as 36px square buttons, "2 of 5", and an optional filmstrip. Arrow keys step, Escape closes.
 * `actions` are the caller's own header buttons for the shown item (give them the `ui-media-button` class).
 */
export function MediaViewer({ items, index, onIndex, onClose, filmstrip = false, onDownload, actions }: {
  items: readonly MediaItem[]; index: number; onIndex(index: number): void; onClose(): void; filmstrip?: boolean; onDownload?(item: MediaItem): void; actions?: ReactNode;
}) {
  const words = useUiText();
  const dialog = useRef<HTMLDialogElement>(null);
  const item = items[index];
  const many = items.length > 1;
  useLayoutEffect(() => {
    const element = dialog.current;
    if (element && !element.open) element.showModal?.();
    return () => { if (element?.open) element.close?.(); };
  }, []);
  // A picture zooms (buttons, + and -, double click, Ctrl or Cmd with the wheel) and pans by dragging while zoomed.
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number; from: { x: number; y: number } } | null>(null);
  const zoomTo = (value: number) => { setZoom(value); if (value === 1) setPan({ x: 0, y: 0 }); };
  useEffect(() => { setZoom(1); setPan({ x: 0, y: 0 }); }, [index]);
  const latest = useRef({ index, onIndex, count: items.length, zoom, image: items[index]?.kind === "image" });
  latest.current = { index, onIndex, count: items.length, zoom, image: items[index]?.kind === "image" };
  useEffect(() => {
    const element = dialog.current;
    const key = (event: KeyboardEvent) => {
      if (latest.current.image && (event.key === "+" || event.key === "=" || event.key === "-")) {
        event.preventDefault();
        const value = nextZoom(latest.current.zoom, event.key === "-" ? -1 : 1);
        setZoom(value); if (value === 1) setPan({ x: 0, y: 0 });
        return;
      }
      const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
      if (!step || latest.current.count < 2) return;
      event.preventDefault();
      latest.current.onIndex(stepIndex(latest.current.index, step, latest.current.count));
    };
    element?.addEventListener("keydown", key);
    return () => element?.removeEventListener("keydown", key);
  }, []);
  if (!item) return null;
  return <dialog ref={dialog} className="ui-media" aria-label={item.title} onCancel={(event) => { event.preventDefault(); onClose(); }}
    onClick={(event) => { if (event.target === event.currentTarget || (event.target as Element).classList.contains("ui-media-stage")) onClose(); }}>
    <header className="ui-media-header">
      <div className="ui-media-title">
        <h2>{item.title}</h2>
        {item.meta && <p>{item.meta}</p>}
      </div>
      {many && <span className="ui-media-count">{words.position(index + 1, items.length)}</span>}
      {item.kind === "image" && <>
        <button type="button" className="ui-media-button" aria-label={words.zoomOut} title={words.zoomOut} disabled={zoom <= 1} onClick={() => zoomTo(nextZoom(zoom, -1))}><ZoomOut size={16} /></button>
        <span className="ui-media-zoom" aria-live="polite">{Math.round(zoom * 100)}%</span>
        <button type="button" className="ui-media-button" aria-label={words.zoomIn} title={words.zoomIn} disabled={zoom >= ZOOMS.at(-1)!} onClick={() => zoomTo(nextZoom(zoom, 1))}><ZoomIn size={16} /></button>
      </>}
      {actions}
      {onDownload && <button type="button" className="ui-media-button" aria-label={words.download} title={words.download} onClick={() => onDownload(item)}><Download size={16} /></button>}
      <button type="button" className="ui-media-button" aria-label={words.close} title={words.close} onClick={onClose} autoFocus><X size={16} /></button>
    </header>
    <div className="ui-media-stage">
      {many && <button type="button" className="ui-media-button ui-media-step" data-dir="prev" aria-label={words.previous} onClick={() => onIndex(stepIndex(index, -1, items.length))}><ChevronLeft size={18} /></button>}
      {item.kind === "image"
        ? <img key={item.src} src={item.src} alt={item.alt ?? item.title} className="ui-media-content" draggable={false} data-zoomed={zoom > 1 || undefined}
          style={zoom > 1 ? { transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` } : undefined}
          onDoubleClick={() => zoomTo(zoom > 1 ? 1 : 2)}
          onWheel={(event) => { if (!event.ctrlKey && !event.metaKey) return; event.preventDefault(); zoomTo(nextZoom(zoom, event.deltaY < 0 ? 1 : -1)); }}
          onPointerDown={(event: ReactPointerEvent<HTMLImageElement>) => { if (zoom <= 1) return; event.currentTarget.setPointerCapture(event.pointerId); drag.current = { x: event.clientX, y: event.clientY, from: pan }; }}
          onPointerMove={(event) => { const start = drag.current; if (start) setPan({ x: start.from.x + event.clientX - start.x, y: start.from.y + event.clientY - start.y }); }}
          onPointerUp={() => { drag.current = null; }} />
        : <video key={item.src} src={item.src} controls className="ui-media-content" />}
      {many && <button type="button" className="ui-media-button ui-media-step" data-dir="next" aria-label={words.next} onClick={() => onIndex(stepIndex(index, 1, items.length))}><ChevronRight size={18} /></button>}
    </div>
    {filmstrip && many && <div className="ui-media-strip" role="listbox" aria-label={words.allItems}>
      {items.map((entry, at) => <button key={`${entry.src}-${at}`} type="button" role="option" aria-selected={at === index} aria-label={entry.title} onClick={() => onIndex(at)}>
        {entry.kind === "image" || entry.thumb ? <img src={entry.thumb ?? entry.src} alt="" /> : <span className="ui-media-strip-blank" />}
      </button>)}
    </div>}
  </dialog>;
}
