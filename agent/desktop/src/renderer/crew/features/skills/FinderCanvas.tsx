import { useState, type DragEvent, type MouseEvent } from "react";
import { ArrowDown, ArrowUp, ChevronRight, FileCode2, FileText, TriangleAlert } from "lucide-react";
import { EmptyState } from "../../../ui/index.js";
import type { Snapshot } from "./api.js";
import { nextSelection, scopeLabel, type Row, type SortKey } from "./finder-model.js";
import { SkillSwitch } from "./SkillsTab.js";
import { SkillName, titleOf } from "./SkillName.js";
import { t as translate, useT } from "../../locales/use-locale.js";

interface CanvasProps {
  snapshot: Snapshot | null; location: string; rows: Row[]; query: string;
  selected: ReadonlySet<string>; anchor: string | null; cut: readonly string[]; sort: { key: SortKey; descending: boolean };
  renaming: string | null; setSort: (sort: { key: SortKey; descending: boolean }) => void; open: (key: string) => void;
  select: (keys: Set<string>, key: string | null) => void; rename: (key: string, name: string) => void; cancelRename: () => void;
  toggle: (row: Row, on: boolean) => void; openFile: (row: Row, path: string) => void; menu: (at: { x: number; y: number }, row: Row) => void;
  /** Dragging a row starts moving the selection (or the row) to another place. */
  dragStart: (event: DragEvent, row: Row) => void; dragEnd: () => void;
}
/** "Enable weekly-report" or "Disable weekly-report here" for a skill's switch. */
export function switchLabel(on: boolean, name: string, here: boolean): string {
  return translate(on ? (here ? "knowledge.skills.disableHere" : "knowledge.skills.disable") : (here ? "knowledge.skills.enableHere" : "knowledge.skills.enable"), { name });
}
const isCode = (path: string) => /\.(?:json|ya?ml|toml|xml|html?|css|csv|tsv|ini|cfg)$/i.test(path);

/** The Finder's list: the shown skills with where each is available and its switch; a row opens to its files. */
export function FinderCanvas(props: CanvasProps) {
  const { snapshot, location, rows, query, selected, sort } = props;
  const t = useT();
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set());
  if (!snapshot) return <p className="skill-finder-empty">{t("knowledge.loading")}</p>;

  if (!rows.length) return <div data-empty=""><EmptyState layout="page">{query ? t("knowledge.skills.canvas.noMatch") : <>
    {location === "library" ? t("skills2.libraryEmpty") : t("knowledge.skills.canvas.empty")}<span className="skill-finder-hint">{t("mem2.finder.emptyHint")}</span></>}</EmptyState></div>;

  const keys = rows.map((row) => row.key);
  const click = (event: MouseEvent, row: Row) => {
    event.stopPropagation();
    const mode = event.shiftKey ? "range" : event.metaKey || event.ctrlKey ? "toggle" : "replace";
    props.select(nextSelection(keys, selected, props.anchor, row.key, mode), row.key);
  };
  const contextMenu = (event: MouseEvent, row: Row) => { event.preventDefault(); event.stopPropagation(); props.menu({ x: event.clientX, y: event.clientY }, row); };
  const name = (row: Row) => props.renaming === row.key
    ? <input className="skill-finder-rename" aria-label={t("knowledge.skills.canvas.renameField", { name: row.name })} autoFocus defaultValue={row.name} onClick={(event) => event.stopPropagation()}
      onChange={(event) => { event.target.value = event.target.value.toLowerCase().replace(/\s/g, "-"); }}
      onKeyDown={(event) => { event.stopPropagation(); if (event.key === "Enter") props.rename(row.key, event.currentTarget.value); if (event.key === "Escape") props.cancelRename(); }}
      onBlur={(event) => props.rename(row.key, event.currentTarget.value)} />
    : <SkillName item={row} />;
  const common = (row: Row) => ({
    "aria-selected": selected.has(row.key), "data-cut": props.cut.includes(row.key) ? "" : undefined, "data-off": row.on || row.readOnly ? undefined : "",
    onClick: (event: MouseEvent) => click(event, row), onDoubleClick: () => props.open(row.key), onContextMenu: (event: MouseEvent) => contextMenu(event, row),
    draggable: props.renaming !== row.key, onDragStart: (event: DragEvent) => props.dragStart(event, row), onDragEnd: props.dragEnd,
  });

  const sortButton = (key: SortKey, label: string) => <button type="button" role="columnheader" aria-sort={sort.key === key ? (sort.descending ? "descending" : "ascending") : "none"}
    onClick={() => props.setSort({ key, descending: sort.key === key ? !sort.descending : false })}>
    {label}{sort.key === key && (sort.descending ? <ArrowDown size={11} /> : <ArrowUp size={11} />)}</button>;
  const sections = location.startsWith("bot:") || location.startsWith("channel:");
  return <div role="grid" aria-multiselectable="true" aria-label={t("knowledge.skills.canvas.skills")} className="skill-finder-list">
    <div role="row" className="skill-finder-head">{sortButton("name", t("knowledge.skills.canvas.name"))}{sortButton("scope", t(location.startsWith("found:") ? "knowledge.skills.canvas.source" : "knowledge.skills.canvas.availableTo"))}<span role="columnheader">{t("knowledge.skills.canvas.on")}</span></div>
    {rows.map((row, index) => <div key={row.key} role="presentation">
      {sections && (index === 0 || rows[index - 1]!.section !== row.section) && <p className="skill-finder-section">{t(row.section === "own" ? "knowledge.skills.canvas.onlyHere" : "knowledge.skills.canvas.fromLibrary")}</p>}
      <div role="row" className="skill-finder-row" {...common(row)}>
        <span role="gridcell" className="skill-finder-name">
          <button type="button" className="skill-finder-chevron" aria-label={t(expanded.has(row.key) ? "knowledge.skills.canvas.hideFiles" : "knowledge.skills.canvas.showFiles", { name: titleOf(row) })} aria-expanded={expanded.has(row.key)}
            onClick={(event) => { event.stopPropagation(); const next = new Set(expanded); if (next.has(row.key)) next.delete(row.key); else next.add(row.key); setExpanded(next); }}>
            <ChevronRight size={12} /></button>
          <span className="min-w-0"><span className="flex items-center gap-1.5">{name(row)}{row.warnings.length > 0 && <TriangleAlert size={12} className="skill-finder-warn" aria-label={t("knowledge.skills.canvas.warnings")} />}
            {!row.reviewed && <span className="skill-finder-meta">{t("knowledge.skills.needsReview")}</span>}</span>
            <span className="skill-finder-description">{row.description}</span></span>
        </span>
        <span role="gridcell" className="truncate text-muted" title={row.source ?? scopeLabel(row, snapshot)}>{scopeLabel(row, snapshot)}</span>
        <span role="gridcell">{!row.readOnly && <SkillSwitch on={row.on} label={switchLabel(row.on, titleOf(row), !!row.forLocation)} toggle={(on) => props.toggle(row, on)} />}</span>
      </div>
      {expanded.has(row.key) && row.files.map((path) => <div key={path} className="skill-finder-file" onClick={(event) => { click(event, row); props.openFile(row, path); }}>
        {isCode(path) ? <FileCode2 size={12} aria-hidden="true" /> : <FileText size={12} aria-hidden="true" />}{path}</div>)}
    </div>)}
  </div>;
}

