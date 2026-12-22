import { Fragment, useState, type DragEvent } from "react";
import { ChevronRight } from "lucide-react";
import { useT } from "../../locales/use-locale.js";

/** The drag type of skill rows moved inside the Finder; the data is the keys as JSON. */
export const SKILL_DRAG = "application/x-crew-skill-keys";
export const isSkillDrag = (transfer: DataTransfer | null) => !!transfer && [...transfer.types].includes(SKILL_DRAG);
export function draggedKeys(transfer: DataTransfer): string[] {
  try { const keys = JSON.parse(transfer.getData(SKILL_DRAG)) as unknown; return Array.isArray(keys) ? keys.filter((key): key is string => typeof key === "string") : []; }
  catch { return []; }
}

/** Drop-target props for a place that takes dragged skills: highlighted while a skill hovers over it. */
export function useSkillTarget(accepts: boolean, drop: (event: DragEvent) => void) {
  const [over, setOver] = useState(false);
  if (!accepts) return { "data-drop": undefined };
  return {
    "data-drop": over ? "over" : "",
    onDragOver: (event: DragEvent) => { if (isSkillDrag(event.dataTransfer)) { event.preventDefault(); event.stopPropagation(); event.dataTransfer.dropEffect = event.altKey ? "copy" : "move"; setOver(true); } },
    onDragLeave: () => setOver(false),
    onDrop: (event: DragEvent) => { if (!isSkillDrag(event.dataTransfer)) return; event.preventDefault(); event.stopPropagation(); setOver(false); drop(event); },
  };
}

function Crumb({ label, location, current, writable, open, drop }: { label: string; location: string; current: boolean; writable: boolean; open: (location: string) => void; drop: (location: string, event: DragEvent) => void }) {
  const target = useSkillTarget(writable && !current, (event) => drop(location, event));
  return current ? <span className="skill-finder-crumb" aria-current="location" {...target}>{label}</span>
    : <button type="button" className="skill-finder-crumb" onClick={() => open(location)} {...target}>{label}</button>;
}

function Chip({ label, location, drop }: { label: string; location: string; drop: (location: string, event: DragEvent) => void }) {
  const target = useSkillTarget(true, (event) => drop(location, event));
  return <span className="skill-finder-target" role="listitem" aria-label={label} {...target}>{label}</span>;
}

/**
 * The bar under the list: where the Finder is (each step opens it and takes dropped skills) and how
 * many items are shown or selected. While skills are dragged it lists the places they can go.
 */
export function FinderStatus({ crumbs, items, selected, dragging, targets, writable, open, drop }: {
  crumbs: { location: string; label: string }[]; items: number; selected: number; dragging: boolean;
  targets: { location: string; label: string }[]; writable: (location: string) => boolean;
  open: (location: string) => void; drop: (location: string, event: DragEvent) => void;
}) {
  const t = useT();
  if (dragging && targets.length) return <div className="skill-finder-status" data-dragging="">
    <span className="skill-finder-meta">{t("mem2.finder.dropOn")}</span>
    <div role="list" aria-label={t("mem2.finder.dropTargets")} className="skill-finder-targets">
      {targets.map((target) => <Chip key={target.location} label={target.label} location={target.location} drop={drop} />)}
    </div>
  </div>;
  return <div className="skill-finder-status">
    <nav aria-label={t("mem2.finder.path")} className="skill-finder-crumbs">
      {crumbs.map((crumb, index) => <Fragment key={crumb.location}>
        {index > 0 && <ChevronRight size={11} aria-hidden="true" className="shrink-0 text-muted rtl:-scale-x-100" />}
        <Crumb {...crumb} current={index === crumbs.length - 1} writable={writable(crumb.location)} open={open} drop={drop} />
      </Fragment>)}
    </nav>
    <span className="skill-finder-meta shrink-0" role="status">{selected ? t("mem2.finder.selected", { count: selected }) : t("knowledge.skills.finder.items", { count: items })}</span>
  </div>;
}
