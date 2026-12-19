import { useCallback, useState, type MouseEvent } from "react";
import { ChevronRight, Map as MapIcon, MoreHorizontal, Plus } from "lucide-react";
import type { CrewColor } from "../../../../shared.js";
import type { Department } from "../../../../crew-departments.js";
import { BotAvatar, avatarState } from "../../Avatar.js";
import { IconButton, Menu, rectOf, type Anchor, type MenuEntry } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { currentLocale, useT } from "../../locales/use-locale.js";
import { act, api, membersOf, openDialog, openGroupChat, reload, setMap, useDepartments } from "./store.js";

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

/** The colors a department can take: the six its map dot draws (the bot palette has more). */
const DEPARTMENT_COLORS = ["green", "blue", "violet", "amber", "rose", "slate"] as const satisfies readonly CrewColor[];

/** A department's actions, with its color as a submenu (the map tile's dot). */
export function DepartmentMenu({ view, department, index, list, at, close }: {
  view: CrewView; department: Department; index: number; list: Department[]; at: Anchor; close: () => void;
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
    { id: "rename", label: t("teams.dept.menu.rename"), run: () => openDialog({ kind: "rename", id: department.id }) },
    { id: "template", label: t("teams.dept.menu.template"), disabled: empty, run: () => openDialog({ kind: "template", id: department.id }) },
    { id: "color", label: t("crew.editor.color"), submenu: [
      { id: "color-none", label: t("teams.dept.noColor"), checked: department.color === null, run: color(null) },
      ...DEPARTMENT_COLORS.map((value): MenuEntry => ({ id: `color-${value}`, label: t(`color.${value}`), checked: department.color === value, run: color(value) })),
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

/** The sidebar's Departments: each one folds open to its bots. */
export function DepartmentsSection({ view }: { view: CrewView }) {
  const t = useT();
  const { list, problem } = useDepartments();
  const [collapsed, setCollapsed] = useState(readCollapsed);
  const [menu, setMenu] = useState<{ id: string; at: Anchor } | null>(null);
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
  return <section className="crew-section" aria-label={t("teams.dept.title")}>
    <div className="sidebar-group-heading"><h2 className="ps-2">{t("teams.dept.title")}</h2>
      <span className="flex">
        <IconButton label={t("teams.dept.openMap")} title={t("teams.dept.map")} icon={<MapIcon size={15} />} onClick={() => setMap(true)} />
        <IconButton label={t("teams.dept.create")} icon={<Plus size={15} />} onClick={() => openDialog({ kind: "create" })} />
      </span>
    </div>
    {problem && <p role="alert" className="px-2 py-1 text-xs text-danger">{problem}</p>}
    {!list.length && <p className="px-2 py-1 text-xs leading-5 text-muted">{t("teams.dept.empty")}</p>}
    <div className="flex flex-col gap-0.5">
      {list.map((department, index) => {
        const members = membersOf(department, view.roster.bots);
        const shut = collapsed.has(department.id);
        const working = members.filter((bot) => view.activity({ kind: "bot", id: bot.id }).working).length;
        const waiting = members.filter((bot) => view.activity({ kind: "bot", id: bot.id }).awaitingApproval).length;
        const unread = members.some((bot) => bot.unread);
        return <div key={department.id} className="crew-row-wrap crew-dept-wrap group relative" onContextMenu={open(department.id)}>
          <button className="crew-dept-head" aria-expanded={!shut} aria-label={t("teams.dept.headLabel", { name: department.name, details: new Intl.ListFormat(currentLocale(), { style: "narrow", type: "unit" }).format([
              ...department.paused ? [t("teams.dept.pausedState")] : [], t("crew.profile.botCount", { count: members.length }), ...waiting ? [t("teams.dept.waitingForYou", { count: waiting })] : []]) })}
            onClick={() => toggle(department.id)}
            onKeyDown={(event) => {
              if (event.altKey && (event.key === "ArrowUp" || event.key === "ArrowDown")) { event.preventDefault(); void reorder(list, index, event.key === "ArrowUp" ? -1 : 1, view.report); }
              if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) open(department.id)(event as unknown as MouseEvent);
            }}>
            <ChevronRight size={13} className="crew-dept-chevron" aria-hidden="true" />
            <span className="min-w-0 flex-1 truncate">{department.name}</span>
            {department.paused && <span className="crew-row-tag">{t("teams.dept.paused")}</span>}
            {shut && waiting > 0 && <span className="crew-row-tag" data-tone="approval">{t("teams.dept.waiting", { count: waiting })}</span>}
            {shut && !waiting && working > 0 && <span className="crew-row-tag">{t("teams.dept.working", { count: working })}</span>}
            {shut && !waiting && !working && unread && <span className="crew-unread" aria-hidden="true" />}
            <span className="crew-dept-count">{members.length}</span>
          </button>
          <button className="crew-row-more icon-button" aria-label={t("teams.dept.actionsFor", { name: department.name })} aria-haspopup="menu" onClick={open(department.id)}><MoreHorizontal size={14} /></button>
          {!shut && members.length > 0 && <div className="crew-dept-members">
            {members.map((bot) => {
              const activity = view.activity({ kind: "bot", id: bot.id });
              return <button key={bot.id} className="crew-dept-member" data-paused={department.paused ? "" : undefined} aria-current={view.selected?.kind === "bot" && view.selected.id === bot.id ? "page" : undefined}
                onClick={() => view.select({ kind: "bot", id: bot.id })}>
                <BotAvatar bot={bot} size={20} state={avatarState(activity)} />
                <span className="min-w-0 flex-1 truncate">{bot.name}</span>
                {bot.id === department.chiefId && <span className="crew-row-tag">{t("teams.dept.chief")}</span>}
              </button>;
            })}
          </div>}
        </div>;
      })}
    </div>
    {menu && menuOf && <DepartmentMenu view={view} department={menuOf} index={list.indexOf(menuOf)} list={list} at={menu.at} close={closeMenu} />}
  </section>;
}
