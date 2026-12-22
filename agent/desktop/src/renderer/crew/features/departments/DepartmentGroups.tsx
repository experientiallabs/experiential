import { Fragment, useCallback, useState, type DragEvent, type MouseEvent, type ReactNode } from "react";
import { ChevronRight, MoreHorizontal, Plus } from "lucide-react";
import { crewColors, type CrewColor } from "../../../../shared.js";
import type { Department } from "../../../../crew-departments.js";
import { Menu, rectOf, type Anchor, type MenuEntry } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { currentLocale, useT } from "../../locales/use-locale.js";
import { RenameField } from "../../sidebar/Rows.js";
import { dragging } from "../../sidebar/drag.js";
import { dropEdge } from "../../sidebar/model.js";
import { act, api, membersOf, openDialog, openGroupChat, reload, setMap, setRenaming, useDepartments } from "./store.js";

const COLLAPSED = "crew-departments-collapsed";
function readCollapsed(): Set<string> {
  try { return new Set(JSON.parse(localStorage.getItem(COLLAPSED) ?? "[]") as string[]); } catch { return new Set(); }
}

/** Moves the department at `index` by `delta` and saves the new order. */
export function reorder(list: Department[], index: number, delta: number, report: (problem: string) => void): Promise<unknown> {
  const target = index + delta;
  if (target < 0 || target >= list.length) return Promise.resolve();
  const ids = list.map((entry) => entry.id);
  [ids[index], ids[target]] = [ids[target]!, ids[index]!];
  return act(async () => { await api.reorder(ids); await reload(); }, report);
}

/** The order after dropping department `id` before or after `target`; null when nothing moves. */
export function droppedOrder(ids: readonly string[], id: string, target: string, edge: "before" | "after"): string[] | null {
  if (id === target || !ids.includes(id) || !ids.includes(target)) return null;
  const rest = ids.filter((entry) => entry !== id);
  const at = rest.indexOf(target) + (edge === "after" ? 1 : 0);
  const next = [...rest.slice(0, at), id, ...rest.slice(at)];
  return next.every((entry, index) => entry === ids[index]) ? null : next;
}

/** The department header being dragged (its own drag, apart from bot rows). */
let draggedDepartment: string | null = null;

/** A department's actions, with its color as a submenu (the map tile's dot). */
export function DepartmentMenu({ view, department, index, list, at, close, inline }: {
  view: CrewView; department: Department; index: number; list: Department[]; at: Anchor; close: () => void;
  /** Rename in the sidebar header's own field instead of a dialog. */
  inline?: boolean;
}) {
  const t = useT();
  const color = (value: CrewColor | null) => () => void act(async () => { await api.setColor(department.id, value); await reload(); }, view.report);
  const markRead = () => void act(async () => {
    await Promise.all(department.botIds.map((id) => window.desktop.crew.markRead({ kind: "bot", id })));
    await view.refresh();
  }, () => view.report(t("teams.dept.markReadFailed")));
  const empty = !department.botIds.length;
  const entries: MenuEntry[] = [
    { id: "members", label: empty ? t("teams.dept.menu.addBots") : t("teams.dept.menu.editBots"), run: () => openDialog({ kind: "members", id: department.id }) },
    { id: "instructions", label: t("teams.dept.menu.instructions"), run: () => openDialog({ kind: "instructions", id: department.id }) },
    { id: "memory", label: t("teams.dept.menu.memory"), run: () => openDialog({ kind: "memory", id: department.id }) },
    { id: "defaults", label: t("teams.dept.menu.defaults"), run: () => openDialog({ kind: "defaults", id: department.id }) },
    { id: "bulk", label: t("teams.dept.menu.bulk"), disabled: empty, run: () => openDialog({ kind: "bulk", id: department.id }) },
    { id: "new-bot", label: t("crew.sidebar.newBot"), run: () => openDialog({ kind: "new-bot", id: department.id }) },
    { id: "group", label: t("teams.dept.menu.groupChat"), disabled: department.botIds.length < 2, run: () => void openGroupChat(department.id, view) },
    { id: "rename", label: t("teams.dept.menu.rename"), run: () => inline ? setRenaming(department.id) : openDialog({ kind: "rename", id: department.id }) },
    { id: "template", label: t("teams.dept.menu.template"), disabled: empty, run: () => openDialog({ kind: "template", id: department.id }) },
    { id: "map", label: t("teams.dept.openMap"), run: () => setMap(true) },
    { id: "color", label: t("crew.editor.color"), submenu: [
      { id: "color-none", label: t("teams.dept.noColor"), checked: department.color === null, run: color(null) },
      ...crewColors.map((value): MenuEntry => ({ id: `color-${value}`, label: t(`color.${value}`), checked: department.color === value, run: color(value) })),
    ] },
    { kind: "separator", id: "sep-order" },
    { id: "up", label: t("teams.dept.menu.moveUp"), disabled: index === 0, run: () => void reorder(list, index, -1, view.report) },
    { id: "down", label: t("teams.dept.menu.moveDown"), disabled: index === list.length - 1, run: () => void reorder(list, index, 1, view.report) },
    { id: "read", label: t("teams.dept.menu.markAllRead"), disabled: empty, run: markRead },
    { id: "pause", label: department.paused ? t("teams.dept.menu.resume") : t("teams.dept.menu.pause"), run: () => void act(async () => { await api.setPaused(department.id, !department.paused); await reload(); }, view.report) },
    { kind: "separator", id: "sep-delete" },
    { id: "delete", label: empty ? t("teams.dept.menu.deleteEmpty") : t("teams.dept.menu.delete"), danger: true, run: () => openDialog({ kind: "delete", id: department.id }) },
  ];
  return <Menu label={t("teams.dept.actionsFor", { name: department.name })} anchor={at} close={close} entries={entries} />;
}

/**
 * The optional department groups at the top of the sidebar's Bots: each one folds open to its bots,
 * drawn by the sidebar's own row (`row`). Nothing shows until a department exists.
 */
export function DepartmentGroups({ view, row }: { view: CrewView; row: (botId: string, note?: string) => ReactNode }) {
  const t = useT();
  const { list, problem, renaming } = useDepartments();
  const [collapsed, setCollapsed] = useState(readCollapsed);
  const [menu, setMenu] = useState<{ id: string; at: Anchor } | null>(null);
  // What a drag over a header would do: take a bot in, or put a dragged department before or after it.
  const [drop, setDrop] = useState<{ id: string; place: "into" | "before" | "after" } | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const toggle = (id: string) => setCollapsed((current) => {
    const next = new Set(current);
    if (!next.delete(id)) next.add(id);
    try { localStorage.setItem(COLLAPSED, JSON.stringify([...next])); } catch { /* the fold is a convenience */ }
    return next;
  });
  const open = (id: string) => (event: MouseEvent) => {
    event.preventDefault();
    setMenu({ id, at: event.type === "contextmenu" && event.clientX ? { x: event.clientX, y: event.clientY } : rectOf(event.currentTarget as HTMLElement) });
  };
  const closeMenu = useCallback(() => setMenu(null), []);
  const menuOf = menu ? list.find((entry) => entry.id === menu.id) : undefined;
  if (!list.length && !problem) return null;

  /** A header takes a dragged bot (row or pinned face) into its department, or a dragged department beside it. */
  function placeOf(department: Department, event: DragEvent): "into" | "before" | "after" | null {
    if (draggedDepartment) {
      if (draggedDepartment === department.id) return null;
      const box = event.currentTarget.getBoundingClientRect();
      return dropEdge(box.top, box.height, event.clientY);
    }
    const source = dragging();
    return source?.kind === "bot" && !department.botIds.includes(source.id) ? "into" : null;
  }
  const headDrag = (department: Department) => ({
    draggable: renaming !== department.id,
    onDragStart: (event: DragEvent) => {
      draggedDepartment = department.id;
      event.dataTransfer.effectAllowed = "move";
      event.dataTransfer.setData("text/plain", department.name);
    },
    onDragEnd: () => { draggedDepartment = null; setDrop(null); },
    onDragOver: (event: DragEvent) => {
      const place = placeOf(department, event);
      if (!place) return;
      event.preventDefault(); event.stopPropagation();
      setDrop((current) => current?.id === department.id && current.place === place ? current : { id: department.id, place });
    },
    onDragLeave: (event: DragEvent) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDrop((current) => current?.id === department.id ? null : current); },
    onDrop: (event: DragEvent) => {
      const place = placeOf(department, event);
      setDrop(null);
      if (!place) return;
      event.preventDefault(); event.stopPropagation();
      if (place === "into") { openDialog({ kind: "confirm-move", botId: dragging()!.id, to: department.id }); return; }
      const moved = draggedDepartment!;
      draggedDepartment = null;
      const ids = droppedOrder(list.map((entry) => entry.id), moved, department.id, place);
      const name = list.find((entry) => entry.id === moved)?.name ?? "";
      if (ids) void act(async () => { await api.reorder(ids); await reload(); setAnnouncement(t("shellui.sidebar.moved", { name, position: ids.indexOf(moved) + 1, total: ids.length })); }, view.report);
    },
  });
  const rename = (department: Department) => (name: string) => {
    setRenaming(null);
    void act(async () => { await api.rename(department.id, name); await reload(); }, view.report);
  };
  return <div className="flex flex-col gap-0.5" role="group" aria-label={t("teams.dept.title")}>
    {problem && <p role="alert" className="px-2 py-1 text-xs text-danger">{problem}</p>}
      {list.map((department, index) => {
        const members = membersOf(department, view.roster.bots);
        const shut = collapsed.has(department.id);
        const working = members.filter((bot) => view.activity({ kind: "bot", id: bot.id }).working).length;
        const waiting = members.filter((bot) => view.activity({ kind: "bot", id: bot.id }).awaitingApproval).length;
        const unread = members.some((bot) => bot.unread);
        const editing = renaming === department.id;
        const dot = department.color && <span className="crew-dept-dot" data-color={department.color} aria-hidden="true" />;
        return <div key={department.id} className="crew-row-wrap crew-dept-wrap group relative" onContextMenu={open(department.id)}>
          <div className="crew-dept-drop" data-drop={drop?.id === department.id ? drop.place : undefined} {...headDrag(department)}>
          {editing
            ? <div className="crew-dept-head" data-editing="">
              <ChevronRight size={13} className="crew-dept-chevron" aria-hidden="true" />{dot}
              <RenameField value={department.name} label={t("teams.dialog.name")} save={rename(department)} cancel={() => setRenaming(null)} />
            </div>
            : <button className="crew-dept-head" aria-expanded={!shut} aria-label={t("teams.dept.headLabel", { name: department.name, details: new Intl.ListFormat(currentLocale(), { style: "narrow", type: "unit" }).format([
              ...department.paused ? [t("teams.dept.pausedState")] : [], t("crew.profile.botCount", { count: members.length }), ...waiting ? [t("teams.dept.waitingForYou", { count: waiting })] : []]) })}
            data-department={department.id}
            onClick={() => toggle(department.id)}
            onKeyDown={(event) => {
              if (event.altKey && (event.key === "ArrowUp" || event.key === "ArrowDown")) { event.preventDefault(); void reorder(list, index, event.key === "ArrowUp" ? -1 : 1, view.report); }
              if (event.key === "F2") { event.preventDefault(); setRenaming(department.id); }
              if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) open(department.id)(event as unknown as MouseEvent);
            }}>
            <ChevronRight size={13} className="crew-dept-chevron" aria-hidden="true" />
            {dot}
            <span className="min-w-0 flex-1 truncate">{department.name}</span>
            {department.paused && <span className="crew-row-tag">{t("teams.dept.paused")}</span>}
            {shut && waiting > 0 && <span className="crew-row-tag" data-tone="approval">{t("teams.dept.waiting", { count: waiting })}</span>}
            {shut && !waiting && working > 0 && <span className="crew-row-tag">{t("teams.dept.working", { count: working })}</span>}
            {shut && !waiting && !working && unread && <span className="crew-unread" aria-hidden="true" />}
            <span className="crew-dept-count">{members.length}</span>
          </button>}
          </div>
          {!editing && <span className="crew-dept-actions">
            <button className="icon-button" aria-label={t("teams.dept.addBotsTo", { name: department.name })} title={t("teams.dept.addBotsTo", { name: department.name })}
              onClick={() => openDialog({ kind: "members", id: department.id })}><Plus size={14} /></button>
            <button className="icon-button" aria-label={t("teams.dept.actionsFor", { name: department.name })} aria-haspopup="menu" onClick={open(department.id)}><MoreHorizontal size={14} /></button>
          </span>}
          {!shut && members.length > 0 && <div className="crew-dept-members">{members.map((bot) => <Fragment key={bot.id}>{row(bot.id, bot.id === department.chiefId ? t("teams.dept.chief") : undefined)}</Fragment>)}</div>}
        </div>;
      })}
    <p className="sr-only" aria-live="polite">{announcement}</p>
    {menu && menuOf && <DepartmentMenu view={view} department={menuOf} index={list.indexOf(menuOf)} list={list} at={menu.at} close={closeMenu} inline />}
  </div>;
}
