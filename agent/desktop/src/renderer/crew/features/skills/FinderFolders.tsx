import { useEffect, useRef, type DragEvent, type KeyboardEvent } from "react";
import { ChevronRight } from "lucide-react";
import type { Snapshot } from "./api.js";
import { useT } from "../../locales/use-locale.js";
import { useSkillTarget } from "./FinderStatus.js";

export interface FolderRow { location: string; label: string; count: number }

/**
 * Every place skills live, as one list: the library and built-in skills, each department with the
 * library skills it grants, each bot and channel, and the folders found on this computer. Pure.
 */
export function folderRows(snapshot: Snapshot, departments: readonly { id: string; name: string }[]): FolderRow[] {
  const library = new Set(snapshot.items.filter((item) => item.location === "library").map((item) => item.name));
  const of = (group: string) => snapshot.folders.filter((folder) => (folder.group === "library") === (group === "library")).map((folder) => ({ location: folder.location, label: folder.label, count: folder.count }));
  return [
    ...of("library"),
    ...departments.map((department) => ({ location: `dept:${department.id}`, label: department.name, count: (snapshot.grants[department.id] ?? []).filter((name) => library.has(name)).length })),
    ...of("other"),
  ];
}

function FolderButton({ row, open, writable, drop, menu }: { row: FolderRow; open: (location: string) => void; writable: boolean; drop: (location: string, event: DragEvent) => void; menu?: (at: { x: number; y: number }, row: FolderRow) => void }) {
  const t = useT();
  const target = useSkillTarget(writable, (event) => drop(row.location, event));
  return <button type="button" className="skill-finder-folder" onClick={() => open(row.location)} {...target}
    onContextMenu={menu ? (event) => { event.preventDefault(); event.stopPropagation(); menu({ x: event.clientX, y: event.clientY }, row); } : undefined}
    onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); event.stopPropagation(); open(row.location); } }}>
    <span className="min-w-0 flex-1 truncate">{row.label}</span>
    <span className="skill-finder-meta">{t("knowledge.skills.finder.items", { count: row.count })}</span>
    <ChevronRight size={13} aria-hidden="true" className="shrink-0 text-muted rtl:-scale-x-100" />
  </button>;
}

/**
 * The Finder's "All folders": one row per place with its count; Enter or a click opens it, a place that
 * takes skills takes dragged ones, and right click offers the place's menu. Arrow keys move between rows.
 */
export function FinderFolders({ rows, open, writable = () => false, drop = () => {}, menu }: {
  rows: FolderRow[]; open: (location: string) => void; writable?: (location: string) => boolean;
  drop?: (location: string, event: DragEvent) => void; menu?: (at: { x: number; y: number }, row: FolderRow) => void;
}) {
  const t = useT();
  const list = useRef<HTMLUListElement>(null);
  useEffect(() => { list.current?.querySelector<HTMLButtonElement>("button")?.focus(); }, []);
  function onKeyDown(event: KeyboardEvent<HTMLUListElement>) {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault(); event.stopPropagation();
    const buttons = [...(list.current?.querySelectorAll<HTMLButtonElement>("button") ?? [])];
    const index = buttons.indexOf(document.activeElement as HTMLButtonElement);
    buttons[Math.max(0, Math.min(buttons.length - 1, index + (event.key === "ArrowDown" ? 1 : -1)))]?.focus();
  }
  return <ul ref={list} className="skill-finder-folders" aria-label={t("knowledge.skills.finder.allFolders")} onKeyDown={onKeyDown}>
    {rows.map((row) => <li key={row.location}><FolderButton row={row} open={open} writable={writable(row.location)} drop={drop} menu={menu} /></li>)}
  </ul>;
}
