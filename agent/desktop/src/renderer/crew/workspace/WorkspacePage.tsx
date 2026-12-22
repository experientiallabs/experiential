import { useEffect, useRef, useState } from "react";
import { unlock, useDiscovery, type DiscoveryView } from "../discovery/store.js";
import { WORKSPACE_GATES, workspaceEntryShows } from "../discovery/gates.js";
import { Badge } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { workspaceEntries, type WorkspaceEntry } from "../slots/workspace.js";
import type { CrewView } from "../slots/types.js";
import { PageShell } from "./PageShell.js";
import { closeWorkspace, markFromWorkspace } from "./store.js";
import { willOpenPage } from "../features/navigation/history.js";

function Entry({ entry, view, discovery, all }: { entry: WorkspaceEntry; view: CrewView; discovery: DiscoveryView | null; all: boolean }) {
  const count = entry.useCount?.(view) ?? 0;
  const detail = entry.useDetail?.(view) ?? null;
  const hidden = entry.useHidden?.(view) ?? false;
  // A page the person has not reached waits behind Show all, unless something is already in it.
  if (hidden || (!all && !workspaceEntryShows(discovery, entry.id, count > 0 || detail !== null))) return null;
  return <li>
    <button type="button" className="crew-workspace-entry" aria-label={entry.label()} aria-description={count ? String(count) : undefined}
      onClick={() => { const gate = WORKSPACE_GATES[entry.id]; if (gate) unlock(gate); closeWorkspace(); markFromWorkspace(); willOpenPage(() => entry.open(view)); entry.open(view); }}>
      <span className="crew-workspace-icon" aria-hidden="true">{entry.icon}</span>
      <span className="crew-workspace-copy">
        <span className="crew-workspace-name"><span className="truncate">{entry.label()}</span><span aria-hidden="true"><Badge count={count} tone="attention" /></span></span>
        <span>{detail ?? entry.description()}</span>
      </span>
    </button>
  </li>;
}

/** Workspace: one page listing every place that is not a chat (Board, Files, Meeting notes, ...). */
export function WorkspacePage({ view }: { view: CrewView }) {
  const t = useT();
  const discovery = useDiscovery();
  const [all, setAll] = useState(false);
  const selected = useRef(view.selected);
  // Opening a chat (a sidebar row, the palette) leaves the page.
  useEffect(() => { if (view.selected !== selected.current) closeWorkspace(); }, [view.selected]);
  // The index's first place takes focus, so arrows and Enter work at once.
  useEffect(() => { const frame = requestAnimationFrame(() => document.querySelector<HTMLElement>(".crew-workspace-entry")?.focus()); return () => cancelAnimationFrame(frame); }, []);
  return <PageShell title={t("ui.workspace")} close={closeWorkspace} inWorkspace={false}>
    <ul className="crew-workspace-list">
      {workspaceEntries.entries().map((entry) => <Entry key={entry.id} entry={entry} view={view} discovery={discovery} all={all || !!discovery?.showAll} />)}
      {!all && !discovery?.showAll && <li><button type="button" className="crew-workspace-entry crew-workspace-more" onClick={() => setAll(true)}>
        <span className="crew-workspace-icon" aria-hidden="true" />
        <span className="crew-workspace-copy"><span className="crew-workspace-name">{t("discovery.showAllPages")}</span></span>
      </button></li>}
    </ul>
  </PageShell>;
}
