import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { X } from "lucide-react";
import type { SidePane, SidePaneProps } from "../slots/types.js";
import { useT } from "../locales/use-locale.js";
import { inlineSign } from "../../ui/index.js";
import { applyToastPlacement, clearToastPlacement, toastPlacement } from "./toast-placement.js";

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
  const drag = useRef<{ x: number; width: number; sign: 1 | -1 } | null>(null);
  const frame = useRef<HTMLElement>(null);
  const title = pane.title(props);
  // The window's toasts stay off the pane: on the chat column beside it (left of it, or right in a
  // right-to-left window), or on the widest free stretch when the column is narrow (toast-placement.ts).
  useEffect(() => {
    const element = frame.current;
    const column = element?.parentElement?.querySelector<HTMLElement>(".crew-chat-column");
    if (!element || !column) return;
    const root = document.documentElement;
    const workspace = document.getElementById("workspace-panel");
    const span = (box: DOMRect) => ({ left: box.left, right: box.right });
    const place = () => {
      const shown = workspace && !workspace.hidden && workspace.getBoundingClientRect().width > 0 ? span(workspace.getBoundingClientRect()) : null;
      applyToastPlacement(root, toastPlacement({ viewport: window.innerWidth, column: span(column.getBoundingClientRect()), pane: span(element.getBoundingClientRect()), workspace: shown }));
    };
    place();
    const observer = new ResizeObserver(place);
    for (const target of [element, column, element.parentElement!, ...(workspace ? [workspace] : [])]) observer.observe(target);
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
        // The pane sits on the inline-end side: the arrow pointing away from it (toward the chat) grows it.
        const grow = inlineSign(event.currentTarget) === 1 ? "ArrowLeft" : "ArrowRight";
        if (event.key === "ArrowLeft" || event.key === "ArrowRight") { event.preventDefault(); resize(width + (event.key === grow ? 24 : -24)); }
      }}
      onPointerDown={(event: PointerEvent<HTMLDivElement>) => { event.currentTarget.setPointerCapture(event.pointerId); drag.current = { x: event.clientX, width, sign: inlineSign(event.currentTarget) }; }}
      onPointerMove={(event) => { if (drag.current) resize(drag.current.width + (drag.current.x - event.clientX) * drag.current.sign); }}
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
