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

/** Narrower than this, the chat column cannot hold a readable toast: the stack keeps its window-centered place. */
const MIN_TOAST_ROOM = 200;

/** Centers the toast stack on the chat column's box; a column too narrow leaves the default placement. */
export function placeToasts(root: HTMLElement, column: { left: number; width: number }): void {
  const room = column.width - 32;
  if (room < MIN_TOAST_ROOM) { clearToastPlacement(root); return; }
  root.style.setProperty("--crew-toast-center", `${Math.round(column.left + column.width / 2)}px`);
  root.style.setProperty("--crew-toast-room", `${Math.round(room)}px`);
}
export function clearToastPlacement(root: HTMLElement): void {
  root.style.removeProperty("--crew-toast-center");
  root.style.removeProperty("--crew-toast-room");
}

/** The frame of a feature's pane beside the chat: a resizable divider, its heading, actions and close. */
export function SidePaneFrame({ pane, props }: { pane: SidePane; props: SidePaneProps }) {
  const t = useT();
  const [width, setWidth] = useState(() => storedWidth(pane.id));
  const drag = useRef<{ x: number; width: number } | null>(null);
  const frame = useRef<HTMLElement>(null);
  const title = pane.title(props);
  // The window's toasts center on the chat column beside the pane (left of it, or right in a
  // right-to-left window), so a notice never covers the pane's heading.
  useEffect(() => {
    const element = frame.current;
    const column = element?.parentElement?.querySelector<HTMLElement>(".crew-chat-column");
    if (!element || !column) return;
    const root = document.documentElement;
    const place = () => placeToasts(root, column.getBoundingClientRect());
    place();
    const observer = new ResizeObserver(place);
    for (const target of [element, column, element.parentElement!]) observer.observe(target);
    // A direction change moves the pane to the other side without resizing anything.
    const direction = new MutationObserver(place);
    direction.observe(root, { attributes: true, attributeFilter: ["dir"] });
    window.addEventListener("resize", place);
    return () => { observer.disconnect(); direction.disconnect(); window.removeEventListener("resize", place); clearToastPlacement(root); };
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
