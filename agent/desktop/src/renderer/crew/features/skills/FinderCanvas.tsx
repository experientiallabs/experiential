import { useState, type DragEvent, type MouseEvent } from "react";
import { ArrowDown, ArrowUp, ChevronRight, FileCode2, FileText, Folder, TriangleAlert } from "lucide-react";
import type { Snapshot } from "./api.js";
import { SKILL_DRAG, hasSkills } from "./finder-drop.js";
import { isSkillLocation, nextSelection, scopeLabel, skillKeyOf, type Row, type SortKey } from "./finder-model.js";
import { SkillSwitch } from "./SkillsTab.js";
import { t as translate, useT } from "../../locales/use-locale.js";

interface CanvasProps {
  snapshot: Snapshot | null; location: string; rows: Row[]; view: "list" | "icons"; query: string;
  selected: ReadonlySet<string>; anchor: string | null; cut: readonly string[]; sort: { key: SortKey; descending: boolean }; writable: boolean;
  renaming: string | null; setSort: (sort: { key: SortKey; descending: boolean }) => void; go: (location: string) => void;
  select: (keys: Set<string>, key: string | null) => void; rename: (key: string, name: string) => void; cancelRename: () => void;
  toggle: (row: Row, on: boolean) => void; openFile: (row: Row, path: string) => void; menu: (at: { x: number; y: number }, row: Row) => void; dropOn: (event: DragEvent, to: string) => void;
}
/** "Enable weekly-report" or "Disable weekly-report here" for a skill's switch. */
export function switchLabel(on: boolean, name: string, here: boolean): string {
  return translate(on ? (here ? "knowledge.skills.disableHere" : "knowledge.skills.disable") : (here ? "knowledge.skills.enableHere" : "knowledge.skills.enable"), { name });
}
const isCode = (path: string) => /\.(?:json|ya?ml|toml|xml|html?|css|csv|tsv|ini|cfg)$/i.test(path);

/** The middle of the Finder: folders at the root, a folder's skills (list or icons), or one skill's files. */
export function FinderCanvas(props: CanvasProps) {
  const { snapshot, location, rows, view, query, selected, sort, writable, go } = props;
  const t = useT();
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set());
  if (!snapshot) return <p className="skill-finder-empty">{t("knowledge.loading")}</p>;

  if (isSkillLocation(location)) {
    const item = snapshot.items.find((entry) => entry.key === skillKeyOf(location));
    if (!item) return <p className="skill-finder-empty">{t("knowledge.skills.canvas.gone")}</p>;
    return <div role="grid" aria-label={t("knowledge.skills.canvas.files", { name: item.name })} className="skill-finder-list">
      <div role="row" className="skill-finder-head"><span role="columnheader">{t("knowledge.skills.canvas.name")}</span><span role="columnheader">{t("knowledge.skills.canvas.kind")}</span><span /></div>
      {item.files.map((path) => <div role="row" key={path} className="skill-finder-row"><span role="gridcell" className="skill-finder-name">{path}</span><span role="gridcell">{path === "SKILL.md" ? t("knowledge.skills.canvas.kindSkill") : t("knowledge.skills.canvas.kindFile")}</span><span /></div>)}
    </div>;
  }

  if (location === "root" && !query) {
    const folders = snapshot.folders;
    return view === "icons"
      ? <div className="skill-finder-tiles" role="list" aria-label={t("knowledge.skills.canvas.folders")}>{folders.map((folder) => <button type="button" role="listitem" key={folder.location} className="skill-finder-tile"
        onDoubleClick={() => go(folder.location)} onKeyDown={(event) => { if (event.key === "Enter") go(folder.location); }}
        onDragOver={(event) => { if (!folder.readOnly && hasSkills(event.dataTransfer)) event.preventDefault(); }} onDrop={(event) => props.dropOn(event, folder.location)}>
        <Folder size={40} strokeWidth={1.25} aria-hidden="true" /><span>{folder.label}</span><small>{t("knowledge.skills.finder.items", { count: folder.count })}</small></button>)}</div>
      : <div role="grid" aria-label={t("knowledge.skills.canvas.folders")} className="skill-finder-list">
        <div role="row" className="skill-finder-head"><span role="columnheader">{t("knowledge.skills.canvas.name")}</span><span role="columnheader">{t("knowledge.skills.canvas.itemsColumn")}</span><span /></div>
        {folders.map((folder) => <button type="button" role="row" key={folder.location} className="skill-finder-row" onDoubleClick={() => go(folder.location)}
          onKeyDown={(event) => { if (event.key === "Enter") go(folder.location); }}
          onDragOver={(event) => { if (!folder.readOnly && hasSkills(event.dataTransfer)) event.preventDefault(); }} onDrop={(event) => props.dropOn(event, folder.location)}>
          <span role="gridcell" className="skill-finder-name"><Folder size={14} aria-hidden="true" className="text-muted" />{folder.label}</span>
          <span role="gridcell">{folder.count}</span><span /></button>)}
      </div>;
  }

  if (!rows.length) return <div className="skill-finder-empty" data-empty="">
    <Folder size={36} strokeWidth={1.25} aria-hidden="true" data-empty="" />
    <p data-empty="">{query ? t("knowledge.skills.canvas.noMatch") : t("knowledge.skills.canvas.empty")}</p>
    {!query && writable && <p className="text-xs text-muted" data-empty="">{t("knowledge.skills.canvas.emptyHint")}</p>}
  </div>;

  const keys = rows.map((row) => row.key);
  const click = (event: MouseEvent, row: Row) => {
    event.stopPropagation();
    const mode = event.shiftKey ? "range" : event.metaKey || event.ctrlKey ? "toggle" : "replace";
    props.select(nextSelection(keys, selected, props.anchor, row.key, mode), row.key);
  };
  const dragStart = (event: DragEvent, row: Row) => {
    const dragged = selected.has(row.key) ? [...selected] : [row.key];
    event.dataTransfer.setData(SKILL_DRAG, JSON.stringify(dragged));
    event.dataTransfer.effectAllowed = "copyMove";
  };
  const contextMenu = (event: MouseEvent, row: Row) => { event.preventDefault(); event.stopPropagation(); props.menu({ x: event.clientX, y: event.clientY }, row); };
  const name = (row: Row) => props.renaming === row.key
    ? <input className="skill-finder-rename" aria-label={t("knowledge.skills.canvas.renameField", { name: row.name })} autoFocus defaultValue={row.name} onClick={(event) => event.stopPropagation()}
      onChange={(event) => { event.target.value = event.target.value.toLowerCase().replace(/\s/g, "-"); }}
      onKeyDown={(event) => { event.stopPropagation(); if (event.key === "Enter") props.rename(row.key, event.currentTarget.value); if (event.key === "Escape") props.cancelRename(); }}
      onBlur={(event) => props.rename(row.key, event.currentTarget.value)} />
    : <strong>{row.name}</strong>;
  const common = (row: Row) => ({
    "aria-selected": selected.has(row.key), "data-cut": props.cut.includes(row.key) ? "" : undefined, "data-off": row.on || row.readOnly ? undefined : "",
    draggable: props.renaming !== row.key, onDragStart: (event: DragEvent) => dragStart(event, row),
    onClick: (event: MouseEvent) => click(event, row), onDoubleClick: () => go(`skill:${row.key}`), onContextMenu: (event: MouseEvent) => contextMenu(event, row),
  });

  if (view === "icons") return <div className="skill-finder-tiles" role="listbox" aria-multiselectable="true" aria-label={t("knowledge.skills.canvas.skills")}>
    {rows.map((row) => <div key={row.key} role="option" className="skill-finder-tile" {...common(row)}>
      <span className="relative">{row.files.length > 1 ? <FileCode2 size={40} strokeWidth={1.25} aria-hidden="true" /> : <FileText size={40} strokeWidth={1.25} aria-hidden="true" />}
        {row.warnings.length > 0 && <TriangleAlert size={14} className="skill-finder-badge" aria-label={t("knowledge.skills.canvas.warnings")} />}</span>
      {name(row)}
    </div>)}
  </div>;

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
          <button type="button" className="skill-finder-chevron" aria-label={t(expanded.has(row.key) ? "knowledge.skills.canvas.hideFiles" : "knowledge.skills.canvas.showFiles", { name: row.name })} aria-expanded={expanded.has(row.key)}
            onClick={(event) => { event.stopPropagation(); const next = new Set(expanded); if (next.has(row.key)) next.delete(row.key); else next.add(row.key); setExpanded(next); }}>
            <ChevronRight size={12} /></button>
          <span className="min-w-0"><span className="flex items-center gap-1.5">{name(row)}{row.warnings.length > 0 && <TriangleAlert size={12} className="skill-finder-warn" aria-label={t("knowledge.skills.canvas.warnings")} />}
            {!row.reviewed && <span className="skill-finder-meta">{t("knowledge.skills.needsReview")}</span>}</span>
            <span className="skill-finder-description">{row.description}</span></span>
        </span>
        <span role="gridcell" className="truncate text-muted" title={scopeLabel(row, snapshot)}>{scopeLabel(row, snapshot)}</span>
        <span role="gridcell">{!row.readOnly && <SkillSwitch on={row.on} label={switchLabel(row.on, row.name, !!row.forLocation)} toggle={(on) => props.toggle(row, on)} />}</span>
      </div>
      {expanded.has(row.key) && row.files.map((path) => <div key={path} className="skill-finder-file" onClick={(event) => { click(event, row); props.openFile(row, path); }}>
        {isCode(path) ? <FileCode2 size={12} aria-hidden="true" /> : <FileText size={12} aria-hidden="true" />}{path}</div>)}
    </div>)}
  </div>;
}

