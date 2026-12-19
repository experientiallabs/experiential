import { useEffect, useLayoutEffect, useRef, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, Download, X } from "lucide-react";
import { useUiText } from "./text.js";

export interface MediaItem { kind: "image" | "video"; src: string; title: string; meta?: string; thumb?: string; alt?: string }

/** The index after a step, wrapping at both ends. */
export function stepIndex(index: number, step: number, count: number): number {
  return count ? (index + step + count) % count : 0;
}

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
  const latest = useRef({ index, onIndex, count: items.length });
  latest.current = { index, onIndex, count: items.length };
  useEffect(() => {
    const element = dialog.current;
    const key = (event: KeyboardEvent) => {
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
      {actions}
      {onDownload && <button type="button" className="ui-media-button" aria-label={words.download} title={words.download} onClick={() => onDownload(item)}><Download size={16} /></button>}
      <button type="button" className="ui-media-button" aria-label={words.close} title={words.close} onClick={onClose} autoFocus><X size={16} /></button>
    </header>
    <div className="ui-media-stage">
      {many && <button type="button" className="ui-media-button ui-media-step" data-dir="prev" aria-label={words.previous} onClick={() => onIndex(stepIndex(index, -1, items.length))}><ChevronLeft size={18} /></button>}
      {item.kind === "image"
        ? <img key={item.src} src={item.src} alt={item.alt ?? item.title} className="ui-media-content" />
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
