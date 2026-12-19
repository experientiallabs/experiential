import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { X } from "lucide-react";
import type { SidePane, SidePaneProps } from "../slots/types.js";
import { useT } from "../locales/use-locale.js";

const MIN = 280;
const MAX = 960;
const clamp = (value: number) => Math.min(MAX, Math.max(MIN, Math.round(value)));
const widthKey = (id: string) => `crew-side-pane-width:${id}`;
function storedWidth(id: string): number {
  try { const value = Number(localStorage.getItem(widthKey(id))); return value ? clamp(value) : 440; } catch { return 440; }
}

/** The frame of a feature's pane beside the chat: a resizable divider, its heading, actions and close. */
export function SidePaneFrame({ pane, props }: { pane: SidePane; props: SidePaneProps }) {
  const t = useT();
  const [width, setWidth] = useState(() => storedWidth(pane.id));
  const drag = useRef<{ x: number; width: number } | null>(null);
  const frame = useRef<HTMLElement>(null);
  const title = pane.title(props);
  // The window's toasts center on the space left of the pane, so a notice never covers its heading.
  useEffect(() => {
    const element = frame.current;
    if (!element) return;
    const root = document.documentElement;
    const place = () => root.style.setProperty("--crew-toast-right", `${Math.max(0, window.innerWidth - element.getBoundingClientRect().left)}px`);
    place();
    const observer = new ResizeObserver(place);
    observer.observe(element);
    window.addEventListener("resize", place);
    return () => { observer.disconnect(); window.removeEventListener("resize", place); root.style.removeProperty("--crew-toast-right"); };
  }, []);
  function resize(next: number) {
    const value = clamp(next);
    setWidth(value);
    try { localStorage.setItem(widthKey(pane.id), String(value)); } catch { /* remembered only when storage works */ }
  }
  return <aside ref={frame} className="crew-file-pane crew-side-pane" style={{ width }} aria-label={title} data-pane={pane.id}
    onKeyDown={(event) => { if (event.key === "Escape" && !event.defaultPrevented) { event.stopPropagation(); props.close(); } }}>
    <div className="crew-file-pane-handle" role="separator" aria-orientation="vertical" aria-label={t("slots.sidePane.resize")} tabIndex={0}
      aria-valuemin={MIN} aria-valuemax={MAX} aria-valuenow={width}
      onKeyDown={(event: KeyboardEvent) => {
        if (event.key === "ArrowLeft") { event.preventDefault(); resize(width + 24); }
        if (event.key === "ArrowRight") { event.preventDefault(); resize(width - 24); }
      }}
      onPointerDown={(event: PointerEvent<HTMLDivElement>) => { event.currentTarget.setPointerCapture(event.pointerId); drag.current = { x: event.clientX, width }; }}
      onPointerMove={(event) => { if (drag.current) resize(drag.current.width + drag.current.x - event.clientX); }}
      onPointerUp={() => { drag.current = null; }} />
    <header className="crew-file-pane-head">
      <span className="min-w-0 flex-1 truncate text-[13px] font-medium" title={title}>{title}</span>
      {pane.actions?.(props)}
      <button type="button" className="icon-button" aria-label={pane.closeLabel?.(props) ?? t("slots.sidePane.close")} title={pane.closeLabel?.(props) ?? t("slots.sidePane.close")}
        onClick={props.close}><X size={15} /></button>
    </header>
    <div className="crew-side-pane-body">{pane.render(props)}</div>
  </aside>;
}
