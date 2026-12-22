import { Fragment, useCallback, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent, type WheelEvent } from "react";
import { MessageSquare, Minus, MoreHorizontal, Network, Plus, X } from "lucide-react";
import type { CrewBot } from "../../../../shared.js";
import type { Department } from "../../../../crew-departments.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import { Button, IconButton, Menu, ModelName, StatusDot, rectOf, useMenu, type Anchor, type Status } from "../../../ui/index.js";
import { mapCardExtras } from "../../slots/map.js";
import type { CrewView } from "../../slots/types.js";
import { DepartmentMenu } from "./DepartmentGroups.js";
import { MapComposer } from "./MapComposer.js";
import { EdgeLines, HandOffFooter, mapEdges, useHandOffs } from "./MapEdges.js";
import { useT } from "../../locales/use-locale.js";
import { act, api, membersOf, openDialog, openGroupChat, reload, setMap } from "./store.js";

const MIN_ZOOM = 0.3, MAX_ZOOM = 1.5, TILE = 288, GAP = 48;
const GENERAL = "general";
const GENERAL_POSITION = "crew-map-general";
type Point = { x: number; y: number };
const clamp = (value: number) => Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, value));

/** Where a tile sits before the user places it: a grid in department order, General last. */
function autoPosition(index: number): Point { return { x: (index % 3) * (TILE + GAP), y: Math.floor(index / 3) * 360 }; }
function savedGeneral(): Point | null {
  try { const value = JSON.parse(localStorage.getItem(GENERAL_POSITION) ?? "null") as Point | null; return value && Number.isFinite(value.x) ? value : null; } catch { return null; }
}

function BotCard({ bot, department, chief, view, ringed, flashing, dragging, onPointerDown, arrange, open, linked, choose }: {
  bot: CrewBot; department: Department | null; chief: boolean; view: CrewView; ringed: boolean; flashing: boolean; dragging: boolean;
  onPointerDown: (event: ReactPointerEvent) => void; arrange: (delta: number) => void;
  /** A click on the card (`face`: pressed on the face, which shows hand-offs instead of the bot's settings). */
  open: (face: boolean) => void;
  /** Connected to the chosen card by a hand-off. */
  linked: boolean; choose: () => void;
}) {
  const t = useT();
  const modelName = useModelName();
  // The card captures the pointer while pressed (so it can be dragged), which sends the click to the card: remember where the press began.
  const onFace = useRef(false);
  const activity = view.activity({ kind: "bot", id: bot.id });
  const status: { text: string; dot: Status } | null = department?.paused ? { text: t("teams.dept.paused"), dot: "off" } : activity.awaitingApproval ? { text: t("teams.map.waitingForYou"), dot: "waiting" }
    : activity.working ? { text: t("run.running"), dot: "working" } : activity.queued ? { text: t("crew.sidebar.lineQueued"), dot: "off" } : null;
  return <div className="crew-map-card" data-bot-id={bot.id} data-linked={linked ? "" : undefined} onFocus={choose} data-ringed={ringed ? "" : undefined} data-flash={flashing ? "" : undefined} data-dragging={dragging ? "" : undefined}
    tabIndex={0} aria-label={t("teams.map.cardLabel", { details: [bot.name, ...chief ? [t("teams.map.deptChief")] : [], ...status ? [status.text] : []].join(", ") })}
    onPointerDown={(event) => { onFace.current = !!(event.target as Element).closest(".crew-map-face"); onPointerDown(event); }} onClick={() => open(onFace.current)}
    onKeyDown={(event) => { if (event.key === "Enter" && event.target === event.currentTarget) { event.preventDefault(); open(false); } if (event.altKey && (event.key === "ArrowUp" || event.key === "ArrowDown")) { event.preventDefault(); event.stopPropagation(); arrange(event.key === "ArrowUp" ? -1 : 1); } }}>
    <div className="flex items-center gap-3">
      <button type="button" className="crew-map-face" aria-label={t("teams.map.showHandOffs", { name: bot.name })}
        onClick={(event) => { event.stopPropagation(); choose(); }}><BotAvatar bot={bot} size={36} /></button>
      <div className="min-w-0 flex-1">
        <strong className="block truncate text-[13px] font-semibold">{bot.name}</strong>
        <span className="block truncate text-xs text-muted">{chief ? (department ? t("teams.map.chiefOf", { name: department.name }) : t("teams.dept.chief")) : bot.role || t("crew.thread.bot")}</span>
      </div>
    </div>
    {mapCardExtras.entries().map((extra) => <Fragment key={extra.id}>{extra.render({ bot, view })}</Fragment>)}
    <div className="crew-map-card-foot">
      <IconButton size={24} label={t("teams.map.openChatWith", { name: bot.name })} title={t("teams.map.openChat")} icon={<MessageSquare size={14} />}
        onPointerDown={(event) => event.stopPropagation()} onClick={(event) => { event.stopPropagation(); view.select({ kind: "bot", id: bot.id }); setMap(false); }} />
      {status && <StatusDot status={status.dot}>{status.text}</StatusDot>}
      <button type="button" className="crew-map-model" title={t("teams.map.changeModel", { name: bot.name })} aria-label={t("teams.map.changeModelTo", { name: bot.name, model: modelName(bot.model) })}
        onPointerDown={(event) => event.stopPropagation()} onClick={(event) => { event.stopPropagation(); view.openSettings({ kind: "bot", id: bot.id }); }}><ModelName id={bot.model} /></button>
    </div>
  </div>;
}

/** The team map: departments as tiles on a canvas you pan and zoom, bots as cards you drag between them. */
export function TeamMap({ view, list, announce, live }: { view: CrewView; list: Department[]; announce: (text: string) => void; live: string }) {
  const t = useT();
  const canvas = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<Point>({ x: 64, y: 48 });
  const [moved, setMoved] = useState<Record<string, Point>>({});
  const [general, setGeneral] = useState<Point | null>(savedGeneral);
  const [drag, setDrag] = useState<{ botId: string; from: string; at: Point; over: string | null } | null>(null);
  const [tagged, setTagged] = useState<string[]>([]);
  const [flash, setFlash] = useState<string[]>([]);
  const [menu, setMenu] = useState<{ id: string; at: Anchor } | null>(null);
  const adding = useMenu();
  const overflow = useMenu();
  const gesture = useRef<{ kind: "pan" | "tile" | "card"; id: string; start: Point; origin: Point; moved: boolean } | null>(null);
  const fitted = useRef(false);
  /** The last pointer gesture moved something: its click is a drop, not a click on a card. */
  const dragged = useRef(false);
  const plane = useRef<HTMLDivElement>(null);
  const [chosen, setChosen] = useState<string | null>(null);
  const edges = mapEdges(useHandOffs(), view);
  const linked = new Set(chosen ? edges.flatMap((edge) => edge.fromId === chosen ? [edge.toId] : edge.toId === chosen ? [edge.fromId] : []) : []);
  const closeMenu = useCallback(() => setMenu(null), []);

  const housed = new Set(list.flatMap((entry) => entry.botIds));
  const loose = view.roster.bots.filter((bot) => !housed.has(bot.id));
  const tiles: { id: string; department: Department | null; bots: CrewBot[]; at: Point }[] = [
    ...list.map((department, index) => ({ id: department.id, department, bots: membersOf(department, view.roster.bots), at: moved[department.id] ?? department.position ?? autoPosition(index) })),
    ...(loose.length || !list.length ? [{ id: GENERAL, department: null, bots: loose, at: moved[GENERAL] ?? general ?? autoPosition(list.length) }] : []),
  ];

  const fit = useCallback(() => {
    const box = canvas.current?.getBoundingClientRect();
    const nodes = [...canvas.current?.querySelectorAll<HTMLElement>("[data-tile]") ?? []];
    if (!box || !nodes.length) return;
    const xs = nodes.map((node) => node.offsetLeft), ys = nodes.map((node) => node.offsetTop);
    const right = Math.max(...nodes.map((node) => node.offsetLeft + node.offsetWidth)), bottom = Math.max(...nodes.map((node) => node.offsetTop + node.offsetHeight));
    const left = Math.min(...xs), top = Math.min(...ys);
    const next = clamp(Math.min(1, (box.width - 96) / (right - left), (box.height - 200) / (bottom - top)));
    setZoom(next);
    setPan({ x: (box.width - (right - left) * next) / 2 - left * next, y: Math.max(32, (box.height - 140 - (bottom - top) * next) / 2) - top * next });
  }, []);
  useLayoutEffect(() => { if (!fitted.current && tiles.length) { fitted.current = true; fit(); } });

  /** Zooms by `factor` keeping the canvas point under `at` (window coordinates) still. */
  function zoomAt(factor: number, at?: Point) {
    const box = canvas.current!.getBoundingClientRect();
    const point = at ? { x: at.x - box.left, y: at.y - box.top } : { x: box.width / 2, y: box.height / 2 };
    const next = clamp(zoom * factor);
    setPan({ x: point.x - (point.x - pan.x) * (next / zoom), y: point.y - (point.y - pan.y) * (next / zoom) });
    setZoom(next);
  }
  function wheel(event: WheelEvent) {
    if (event.ctrlKey || event.metaKey) zoomAt(Math.exp(-event.deltaY / 300), { x: event.clientX, y: event.clientY });
    else setPan((current) => ({ x: current.x - event.deltaX, y: current.y - event.deltaY }));
  }
  const tileUnder = (point: Point) => (document.elementFromPoint(point.x, point.y)?.closest("[data-tile]") as HTMLElement | null)?.dataset.tile ?? null;

  function begin(kind: "pan" | "tile" | "card", id: string, origin: Point) {
    return (event: ReactPointerEvent) => {
      if (event.button !== 0) return;
      event.stopPropagation();
      (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
      gesture.current = { kind, id, start: { x: event.clientX, y: event.clientY }, origin, moved: false };
    };
  }
  function move(event: ReactPointerEvent) {
    const current = gesture.current;
    if (!current) return;
    const dx = event.clientX - current.start.x, dy = event.clientY - current.start.y;
    if (!current.moved && Math.hypot(dx, dy) < 4) return;
    current.moved = true;
    if (current.kind === "pan") setPan({ x: current.origin.x + dx, y: current.origin.y + dy });
    else if (current.kind === "tile") setMoved((all) => ({ ...all, [current.id]: { x: current.origin.x + dx / zoom, y: current.origin.y + dy / zoom } }));
    else {
      const at = { x: event.clientX, y: event.clientY };
      const over = tileUnder(at);
      setDrag((state) => ({ botId: current.id, from: state?.from ?? current.origin.x.toString(), at, over }));
      if (over) announce(over === drag?.from ? t("teams.map.dropArrange") : t("teams.map.dropMove", { name: list.find((entry) => entry.id === over)?.name ?? t("teams.map.general") }));
    }
  }
  function end() {
    const current = gesture.current;
    gesture.current = null;
    dragged.current = current?.moved === true;
    if (!current?.moved) { setDrag(null); return; }
    if (current.kind === "tile") {
      const at = moved[current.id];
      if (!at) return;
      if (current.id === GENERAL) { setGeneral(at); try { localStorage.setItem(GENERAL_POSITION, JSON.stringify(at)); } catch { /* per device */ } }
      else void act(async () => { await api.setPosition(current.id, at); await reload(); }, view.report);
    }
    if (current.kind === "card" && drag) {
      const from = drag.from, to = drag.over;
      setDrag(null);
      if (!to || to === from) return;
      const bot = view.roster.bots.find((entry) => entry.id === current.id);
      if (to === GENERAL) void act(async () => { await api.release([current.id]); await reload(); announce(t("teams.map.released", { name: bot?.name ?? t("shell.someone") })); }, view.report);
      else openDialog({ kind: "confirm-move", botId: current.id, to });
    }
  }
  function arrange(tile: (typeof tiles)[number], botId: string, delta: number) {
    if (!tile.department) return;
    const ids = [...tile.department.botIds], index = ids.indexOf(botId), target = index + delta;
    if (index < 0 || target < 0 || target >= ids.length) return;
    [ids[index], ids[target]] = [ids[target]!, ids[index]!];
    const name = view.roster.bots.find((bot) => bot.id === botId)?.name;
    void act(async () => { await api.arrange(tile.department!.id, ids); await reload(); announce(t("teams.map.arranged", { name: name ?? t("shell.someone"), department: tile.department!.name })); }, view.report);
    requestAnimationFrame(() => canvas.current?.querySelector<HTMLElement>(`[data-bot-id="${botId}"]`)?.focus());
  }
  function tileKeys(id: string, at: Point) {
    return (event: KeyboardEvent) => {
      const step = event.shiftKey ? 40 : 10;
      const delta = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[event.key];
      if (!delta || event.altKey) return;
      event.preventDefault();
      const next = { x: at.x + delta[0]!, y: at.y + delta[1]! };
      setMoved((all) => ({ ...all, [id]: next }));
      if (id === GENERAL) { setGeneral(next); try { localStorage.setItem(GENERAL_POSITION, JSON.stringify(next)); } catch { /* per device */ } }
      else void act(() => api.setPosition(id, next), view.report);
    };
  }
  function keys(event: KeyboardEvent) {
    if ((event.target as HTMLElement).closest("textarea, input, [role=menu], dialog")) return;
    if (event.key === "Escape") {
      event.preventDefault();
      if (drag || gesture.current) { gesture.current = null; setDrag(null); announce(t("teams.map.moveCancelled")); }
      else if (menu) setMenu(null);
      else setMap(false);
    } else if (event.key === "+" || event.key === "=") zoomAt(1.2);
    else if (event.key === "-") zoomAt(1 / 1.2);
    else if (event.key === "0") fit();
  }
  useEffect(() => { canvas.current?.focus(); }, []);
  useEffect(() => {
    if (!flash.length) return;
    const timer = setTimeout(() => setFlash([]), 1400);
    return () => clearTimeout(timer);
  }, [flash]);
  const count = view.roster.bots.length;
  const menuOf = menu ? list.find((entry) => entry.id === menu.id) : undefined;

  return <div className="crew-map" role="dialog" aria-modal="true" aria-label={t("teams.dept.map")} onKeyDown={keys}>
    <header className="crew-map-head">
      <div className="min-w-0">
        <h1 className="flex items-baseline gap-2 text-heading font-semibold tracking-[-0.02em]">{t("teams.dept.map")}<span className="text-xs font-normal text-muted">{t("crew.profile.botCount", { count })}</span></h1>
        <p className="truncate text-xs text-muted">{t("teams.map.subtitle")}</p>
      </div>
      <div className="ms-auto flex items-center gap-2">
        {/* Below 960px the two less used actions fold into the More menu instead of disappearing. */}
        <span className="crew-map-wide flex items-center gap-2">
          <Button onClick={() => void openGroupChat("everyone", view)} title={t("teams.map.everyoneHint")}>{t("teams.map.openEveryone")}</Button>
          <Button aria-haspopup="dialog" icon={<Network size={14} />} onClick={() => openDialog({ kind: "coordination" })}>{t("teams.map.coordination")}</Button>
        </span>
        <IconButton className="crew-map-narrow" size={32} label={t("ui.more")} icon={<MoreHorizontal size={16} />} aria-haspopup="menu" aria-expanded={overflow.anchor !== null} onClick={(event) => overflow.toggle(event.currentTarget)} />
        {overflow.anchor && <Menu label={t("ui.more")} anchor={overflow.anchor} align="end" close={overflow.close} entries={[
          { id: "everyone", label: t("teams.map.openEveryone"), run: () => void openGroupChat("everyone", view) },
          { id: "coordination", label: t("teams.map.coordination"), run: () => openDialog({ kind: "coordination" }) },
        ]} />}
        <Button aria-haspopup="menu" aria-expanded={adding.anchor !== null} icon={<Plus size={14} />} onClick={(event) => adding.toggle(event.currentTarget)}>{t("teams.map.add")}</Button>
        {adding.anchor && <Menu label={t("teams.map.add")} anchor={adding.anchor} align="end" close={adding.close} entries={[
          { id: "create", label: t("teams.dept.create"), run: () => openDialog({ kind: "create" }) },
        ]} />}
        <IconButton size={32} label={t("teams.map.close")} icon={<X size={16} />} onClick={() => setMap(false)} />
      </div>
    </header>
    <div ref={canvas} tabIndex={-1} className="crew-map-canvas" aria-label={t("teams.map.canvas")} onWheel={wheel}
      style={{ backgroundSize: `${16 * zoom}px ${16 * zoom}px`, backgroundPosition: `${pan.x}px ${pan.y}px` }}
      onPointerDown={begin("pan", "", pan)} onPointerMove={move} onPointerUp={end} onPointerCancel={end}>
      <div ref={plane} className="crew-map-plane" style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}>
        <EdgeLines edges={edges} plane={plane} zoom={zoom} list={list} revision={JSON.stringify([moved, list.map((entry) => [entry.position, entry.botIds])])} />
        {tiles.map((tile) => <section key={tile.id} data-tile={tile.id} className="crew-map-tile" data-color={tile.department?.color ?? undefined}
          data-over={drag && drag.over === tile.id && drag.from !== tile.id ? "" : undefined} style={{ left: tile.at.x, top: tile.at.y }}
          aria-label={tile.department ? t("teams.map.tileLabel", { name: tile.department.name }) : t("teams.map.noDepartment")}>
          <div className="crew-map-tile-head" tabIndex={0} title={t("teams.map.tileHint")}
            onPointerDown={begin("tile", tile.id, tile.at)} onKeyDown={tileKeys(tile.id, tile.at)}>
            {tile.department?.color && <span className="crew-dept-dot" data-color={tile.department.color} aria-hidden="true" />}
            <h2 className="min-w-0 flex-1 truncate">{tile.department?.name ?? t("teams.map.general")}</h2>
            <span className="text-xs tabular-nums text-muted">{tile.bots.length}</span>
            {tile.department && <IconButton size={24} label={t("teams.map.manage", { name: tile.department.name })} icon={<MoreHorizontal size={14} />} aria-haspopup="menu"
              onPointerDown={(event) => event.stopPropagation()}
              onClick={(event) => setMenu({ id: tile.department!.id, at: rectOf(event.currentTarget) })} />}
          </div>
          <div className="crew-map-cards">
            {tile.bots.length ? tile.bots.map((bot) => <BotCard key={bot.id} bot={bot} department={tile.department} chief={tile.department?.chiefId === bot.id} view={view}
              ringed={tagged.includes(bot.id)} flashing={flash.includes(bot.id)} dragging={drag?.botId === bot.id}
              onPointerDown={(event) => { begin("card", bot.id, { x: 0, y: 0 })(event); setDrag({ botId: bot.id, from: tile.id, at: { x: event.clientX, y: event.clientY }, over: tile.id }); }}
              arrange={(delta) => arrange(tile, bot.id, delta)}
              linked={linked.has(bot.id)} choose={() => setChosen(bot.id)}
              open={(face) => { if (!dragged.current) { if (face) setChosen(bot.id); else view.openSettings({ kind: "bot", id: bot.id }); } dragged.current = false; }} />)
              : <p className="px-1 py-6 text-center text-xs text-muted">{tile.department ? t("teams.map.dragHere") : t("teams.map.allHoused")}</p>}
          </div>
        </section>)}
      </div>
      {drag && gesture.current?.moved && <div className="crew-map-ghost" style={{ left: drag.at.x, top: drag.at.y }} aria-hidden="true">
        {view.roster.bots.find((bot) => bot.id === drag.botId)?.name}
      </div>}
    </div>
    <p className="sr-only" aria-live="polite">{live}</p>
    <div className="crew-map-zoom" role="group" aria-label={t("teams.map.zoom")}>
      <IconButton label={t("teams.map.zoomOut")} icon={<Minus size={14} />} onClick={() => zoomAt(1 / 1.2)} />
      <button type="button" className="crew-map-zoom-value" aria-label={t("teams.map.fit")} title={t("teams.map.fit")} onClick={fit}>{Math.round(zoom * 100)}%</button>
      <IconButton label={t("teams.map.zoomIn")} icon={<Plus size={14} />} onClick={() => zoomAt(1.2)} />
    </div>
    <HandOffFooter edges={edges} bots={view.roster.bots} view={view} />
    <MapComposer bots={view.roster.bots} departments={list} tagged={setTagged} report={view.report} sent={(ids) => { setFlash(ids); setTagged([]); announce(t("teams.map.sent", { count: ids.length })); }} />
    {menu && menuOf && <DepartmentMenu view={view} department={menuOf} index={list.indexOf(menuOf)} list={list} at={menu.at} close={closeMenu} />}
  </div>;
}
