import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { ArrowLeft } from "lucide-react";
import { Badge, Button } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { workspaceEntries, type WorkspaceEntry } from "../slots/workspace.js";
import type { CrewView } from "../slots/types.js";
import { closeWorkspace } from "./store.js";

/** The chat area's box, so the page covers it and leaves the sidebar in place. */
export function useChatArea(): CSSProperties | null {
  const [box, setBox] = useState<CSSProperties | null>(null);
  useLayoutEffect(() => {
    const main = document.querySelector(".app-layout > main");
    if (!main) return;
    const measure = () => { const rect = main.getBoundingClientRect(); setBox({ left: rect.left, top: rect.top, width: rect.width, height: rect.height }); };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(main);
    return () => observer.disconnect();
  }, []);
  return box;
}

function Entry({ entry, view }: { entry: WorkspaceEntry; view: CrewView }) {
  const count = entry.useCount?.(view) ?? 0;
  const detail = entry.useDetail?.(view) ?? null;
  const hidden = entry.useHidden?.(view) ?? false;
  if (hidden) return null;
  return <li>
    <button type="button" className="crew-workspace-entry" aria-label={entry.label()} aria-description={count ? String(count) : undefined}
      onClick={() => { closeWorkspace(); entry.open(view); }}>
      <span className="crew-workspace-icon" aria-hidden="true">{entry.icon}</span>
      <span className="crew-workspace-copy"><strong>{entry.label()}</strong><span>{detail ?? entry.description()}</span></span>
      <span aria-hidden="true"><Badge count={count} tone="attention" /></span>
    </button>
  </li>;
}

/** Workspace: one page listing every place that is not a chat (Board, Files, Meeting notes, ...). */
export function WorkspacePage({ view }: { view: CrewView }) {
  const t = useT();
  const area = useChatArea();
  const page = useRef<HTMLElement>(null);
  const selected = useRef(view.selected);
  // Opening a chat (a sidebar row, the palette) leaves the page.
  useEffect(() => { if (view.selected !== selected.current) closeWorkspace(); }, [view.selected]);
  useEffect(() => { page.current?.querySelector<HTMLElement>(".crew-workspace-entry")?.focus(); }, [area !== null]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || document.querySelector("dialog[open], [data-ui-menu]")) return;
      event.preventDefault(); closeWorkspace();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  if (!area) return null;
  return <section ref={page} className="crew-workspace" aria-label={t("ui.workspace")} style={area}>
    <header className="crew-workspace-head">
      <Button size="sm" icon={<ArrowLeft size={14} />} onClick={closeWorkspace}>{t("teams.board.backToChat")}</Button>
      <h1>{t("ui.workspace")}</h1>
    </header>
    <ul className="crew-workspace-list">
      {workspaceEntries.entries().map((entry) => <Entry key={entry.id} entry={entry} view={view} />)}
    </ul>
  </section>;
}
