import type { DragEvent, MouseEvent } from "react";
import { FileText, TriangleAlert } from "lucide-react";
import { nextSelection, type Row } from "./finder-model.js";
import { SkillName, titleOf } from "./SkillName.js";
import { useT } from "../../locales/use-locale.js";

/**
 * The Finder's icon view: the same rows as tiles, with the same selection, menu, opening and dragging
 * as the list. A skill with warnings carries the warning mark on its tile.
 */
export function FinderIcons({ rows, selected, anchor, cut, select, open, menu, dragStart, dragEnd }: {
  rows: Row[]; selected: ReadonlySet<string>; anchor: string | null; cut: readonly string[];
  select: (keys: Set<string>, key: string | null) => void; open: (key: string) => void; menu: (at: { x: number; y: number }, row: Row) => void;
  dragStart: (event: DragEvent, row: Row) => void; dragEnd: () => void;
}) {
  const t = useT();
  const keys = rows.map((row) => row.key);
  const click = (event: MouseEvent, row: Row) => {
    event.stopPropagation();
    const mode = event.shiftKey ? "range" : event.metaKey || event.ctrlKey ? "toggle" : "replace";
    select(nextSelection(keys, selected, anchor, row.key, mode), row.key);
  };
  return <div role="grid" aria-multiselectable="true" aria-label={t("knowledge.skills.canvas.skills")} className="skill-finder-icons">
    <div role="row" className="contents">
      {rows.map((row) => <div key={row.key} role="gridcell" className="skill-finder-tile" title={titleOf(row)} aria-selected={selected.has(row.key)}
        data-cut={cut.includes(row.key) ? "" : undefined} data-off={row.on || row.readOnly ? undefined : ""} draggable
        onDragStart={(event) => dragStart(event, row)} onDragEnd={dragEnd}
        onClick={(event) => click(event, row)} onDoubleClick={() => open(row.key)}
        onContextMenu={(event) => { event.preventDefault(); event.stopPropagation(); menu({ x: event.clientX, y: event.clientY }, row); }}>
        <span className="skill-finder-tile-icon"><FileText size={28} strokeWidth={1.5} aria-hidden="true" />
          {row.warnings.length > 0 && <TriangleAlert size={12} className="skill-finder-warn skill-finder-tile-badge" aria-label={t("knowledge.skills.canvas.warnings")} />}</span>
        <span className="skill-finder-tile-name"><SkillName item={row} withId={false} /></span>
        {!row.reviewed && <span className="skill-finder-meta">{t("knowledge.skills.needsReview")}</span>}
      </div>)}
    </div>
  </div>;
}
