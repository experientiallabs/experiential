import { useCallback, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type MouseEvent } from "react";
import { ChevronRight, Map as MapIcon, MoreHorizontal, Plus } from "lucide-react";
import { crewColors, type CrewColor } from "../../../../shared.js";
import type { Department } from "../../../../crew-departments.js";
import { BotAvatar, avatarState } from "../../Avatar.js";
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

/** A department's actions, with a row of color swatches. */
export function DepartmentMenu({ view, department, index, list, at, close }: {
  view: CrewView; department: Department; index: number; list: Department[]; at: { x: number; y: number }; close: () => void;
}) {
  const t = useT();
  const menu = useRef<HTMLDivElement>(null);
  useEffect(() => {
    menu.current?.querySelector<HTMLButtonElement>("button")?.focus();
    const away = (event: globalThis.MouseEvent) => { if (!menu.current?.contains(event.target as Node)) close(); };
    window.addEventListener("mousedown", away);
    return () => window.removeEventListener("mousedown", away);
  }, [close]);
  const [top, setTop] = useState(at.y);
  // Keep the whole menu on screen: it opens upward when there is no room below.
  useLayoutEffect(() => {
    const height = menu.current?.offsetHeight ?? 0;
    setTop(Math.max(4, Math.min(at.y, window.innerHeight - height - 8)));
  }, [at.y]);
  const run = (action: () => unknown) => () => { close(); void Promise.resolve().then(action); };
  const color = (value: CrewColor | null) => run(() => act(async () => { await api.setColor(department.id, value); await reload(); }, view.report));
  const markRead = () => act(async () => {
    await Promise.all(department.botIds.map((id) => window.desktop.crew.markRead({ kind: "bot", id })));
    await view.refresh();
  }, () => view.report(t("teams.dept.markReadFailed")));
  function keys(event: KeyboardEvent<HTMLDivElement>) {
    const items = [...menu.current?.querySelectorAll<HTMLButtonElement>("button") ?? []];
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    const move = (next: number) => { event.preventDefault(); items[(next + items.length) % items.length]?.focus(); };
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); close(); }
    else if (event.key === "ArrowDown" || event.key === "ArrowRight") move(at + 1);
    else if (event.key === "ArrowUp" || event.key === "ArrowLeft") move(at - 1);
    else if (event.key === "Tab") close();
  }
  const item = (label: string, action: () => unknown, extra?: { danger?: boolean; disabled?: boolean }) =>
    <button type="button" role="menuitem" disabled={extra?.disabled} data-danger={extra?.danger ? "" : undefined} onClick={run(action)}>{label}</button>;
  return <div ref={menu} role="menu" aria-label={t("teams.dept.actionsFor", { name: department.name })} className="crew-menu" onKeyDown={keys}
    style={{ left: Math.max(4, Math.min(at.x, window.innerWidth - 216)), top, maxHeight: "calc(100vh - 8px)", overflowY: "auto" }}>
    {item(department.botIds.length ? t("teams.dept.menu.editBots") : t("teams.dept.menu.addBots"), () => openDialog({ kind: "members", id: department.id }))}
    {item(t("teams.dept.menu.instructions"), () => openDialog({ kind: "instructions", id: department.id }))}
    {item(t("teams.dept.menu.memory"), () => openDialog({ kind: "memory", id: department.id }))}
    {item(t("teams.dept.menu.defaults"), () => openDialog({ kind: "defaults", id: department.id }))}
    {item(t("teams.dept.menu.bulk"), () => openDialog({ kind: "bulk", id: department.id }), { disabled: !department.botIds.length })}
    {item(t("crew.sidebar.newBot"), () => openDialog({ kind: "new-bot", id: department.id }))}
    {item(t("teams.dept.menu.groupChat"), () => openGroupChat(department.id, view), { disabled: department.botIds.length < 2 })}
    {item(t("teams.dept.menu.rename"), () => openDialog({ kind: "rename", id: department.id }))}
    {item(t("teams.dept.menu.template"), () => openDialog({ kind: "template", id: department.id }), { disabled: !department.botIds.length })}
    <hr />
    <div className="crew-swatches" role="group" aria-label={t("crew.editor.color")}>
      <button type="button" role="menuitemradio" aria-checked={department.color === null} aria-label={t("teams.dept.noColor")} className="crew-swatch" data-none="" onClick={color(null)} />
      {crewColors.map((value) => <button key={value} type="button" role="menuitemradio" aria-checked={department.color === value} aria-label={t(`color.${value}`)}
        className="crew-swatch crew-dept-dot" data-color={value} onClick={color(value)} />)}
    </div>
    <hr />
    {item(t("teams.dept.menu.moveUp"), () => reorder(list, index, -1, view.report), { disabled: index === 0 })}
    {item(t("teams.dept.menu.moveDown"), () => reorder(list, index, 1, view.report), { disabled: index === list.length - 1 })}
    {item(t("teams.dept.menu.markAllRead"), markRead, { disabled: !department.botIds.length })}
    {item(department.paused ? t("teams.dept.menu.resume") : t("teams.dept.menu.pause"), () => act(async () => { await api.setPaused(department.id, !department.paused); await reload(); }, view.report))}
    <hr />
    {item(department.botIds.length ? t("teams.dept.menu.delete") : t("teams.dept.menu.deleteEmpty"), () => openDialog({ kind: "delete", id: department.id }), { danger: true })}
  </div>;
}

/** The sidebar's Departments: each one folds open to its bots. */
export function DepartmentsSection({ view }: { view: CrewView }) {
  const t = useT();
  const { list, problem } = useDepartments();
  const [collapsed, setCollapsed] = useState(readCollapsed);
  const [menu, setMenu] = useState<{ id: string; at: { x: number; y: number } } | null>(null);
  const toggle = (id: string) => setCollapsed((current) => {
    const next = new Set(current);
    if (!next.delete(id)) next.add(id);
    try { localStorage.setItem(COLLAPSED, JSON.stringify([...next])); } catch { /* the fold is a convenience */ }
    return next;
  });
  const open = (id: string) => (event: MouseEvent) => {
    event.preventDefault();
    const box = (event.currentTarget as HTMLElement).getBoundingClientRect();
    setMenu({ id, at: event.type === "contextmenu" && event.clientX ? { x: event.clientX, y: event.clientY } : { x: box.right - 8, y: box.bottom } });
  };
  const closeMenu = useCallback(() => setMenu(null), []);
  const menuOf = menu ? list.find((entry) => entry.id === menu.id) : undefined;
  return <section className="crew-section" aria-label={t("teams.dept.title")}>
    <div className="sidebar-group-heading"><h2 className="ps-2">{t("teams.dept.title")}</h2>
      <span className="flex">
        <button className="icon-button" aria-label={t("teams.dept.openMap")} title={t("teams.dept.map")} onClick={() => setMap(true)}><MapIcon size={15} /></button>
        <button className="icon-button" aria-label={t("teams.dept.create")} title={t("teams.dept.create")} onClick={() => openDialog({ kind: "create" })}><Plus size={15} /></button>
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
            {department.color && <span className="crew-dept-dot" data-color={department.color} aria-hidden="true" />}
            <span className="min-w-0 flex-1 truncate">{department.name}</span>
            {department.paused && <span className="crew-row-tag">{t("teams.dept.paused")}</span>}
            {shut && waiting > 0 && <span className="crew-row-tag" data-tone="approval">{t("teams.dept.waiting", { count: waiting })}</span>}
            {shut && !waiting && working > 0 && <span className="crew-row-tag">{t("teams.dept.working", { count: working })}</span>}
            {shut && !waiting && !working && unread && <span className="crew-unread" aria-hidden="true" />}
            <span className="crew-dept-count">{members.length}</span>
          </button>
          <button className="crew-row-more icon-button" aria-label={t("teams.dept.actionsFor", { name: department.name })} aria-haspopup="menu" onClick={open(department.id)}><MoreHorizontal size={14} /></button>
          {!shut && <div className="crew-dept-members">
            {members.length ? members.map((bot) => {
              const activity = view.activity({ kind: "bot", id: bot.id });
              return <button key={bot.id} className="crew-dept-member" data-paused={department.paused ? "" : undefined} aria-current={view.selected?.kind === "bot" && view.selected.id === bot.id ? "page" : undefined}
                onClick={() => view.select({ kind: "bot", id: bot.id })}>
                <BotAvatar bot={bot} size={20} state={avatarState(activity)} />
                <span className="min-w-0 flex-1 truncate">{bot.name}</span>
                {bot.id === department.chiefId && <span className="crew-row-tag">{t("teams.dept.chief")}</span>}
              </button>;
            }) : <p className="px-2 py-1 text-[11px] text-muted">{t("crew.sidebar.noBots")}</p>}
          </div>}
        </div>;
      })}
    </div>
    {menu && menuOf && <DepartmentMenu view={view} department={menuOf} index={list.indexOf(menuOf)} list={list} at={menu.at} close={closeMenu} />}
  </section>;
}
