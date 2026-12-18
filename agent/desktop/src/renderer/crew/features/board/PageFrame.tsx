import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ArrowLeft } from "lucide-react";
import { useT } from "../../locales/use-locale.js";
import { closeBoard } from "./state.js";

export interface ChatArea { left: number; top: number; width: number; height: number }

/** The chat area's box, so a page covers it and leaves the sidebar in place. */
function useChatArea(): ChatArea | null {
  const [box, setBox] = useState<ChatArea | null>(null);
  useLayoutEffect(() => {
    const main = document.querySelector(".app-layout > main");
    if (!main) return;
    const measure = () => { const rect = main.getBoundingClientRect(); setBox({ left: rect.left, top: rect.top, width: rect.width, height: rect.height }); };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(main);
    window.addEventListener("resize", measure);
    return () => { observer.disconnect(); window.removeEventListener("resize", measure); };
  }, []);
  return box;
}

/**
 * A full page over the chat area with "Back to chat" and a title. Escape closes it wherever focus
 * is, unless a menu or dialog of the page (`layered`) takes it first.
 */
export function PageFrame({ label, actions, layered, children }: { label: string; actions?: ReactNode; layered: boolean; children: (area: ChatArea) => ReactNode }) {
  const t = useT();
  const area = useChatArea();
  const page = useRef<HTMLElement>(null);
  const covered = useRef(layered);
  covered.current = layered;
  useEffect(() => { page.current?.querySelector<HTMLElement>("h1")?.focus(); }, [area !== null]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || covered.current || document.querySelector("dialog[open]")) return;
      event.preventDefault(); closeBoard();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  if (!area) return null;
  return <section ref={page} className="board-page" aria-label={label} style={area}>
    <header className="board-header">
      <button type="button" className="button" onClick={closeBoard}><ArrowLeft size={14} />{t("teams.board.backToChat")}</button>
      <h1 tabIndex={-1}>{label}</h1>
      {actions && <div className="board-filters">{actions}</div>}
    </header>
    {children(area)}
  </section>;
}
