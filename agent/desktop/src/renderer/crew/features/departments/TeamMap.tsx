import { Fragment, useCallback, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent, type WheelEvent } from "react";
import { MessageSquare, Minus, MoreHorizontal, Network, Plus, X } from "lucide-react";
import type { CrewBot } from "../../../../shared.js";
import type { Department } from "../../../../crew-departments.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { BotAvatar, avatarState } from "../../Avatar.js";
import { mapCardExtras } from "../../slots/map.js";
import type { CrewView } from "../../slots/types.js";
import { DepartmentMenu } from "./DepartmentsSection.js";
import { MapComposer } from "./MapComposer.js";
import { EdgeLines, HandOffFooter, mapEdges, useHandOffs } from "./MapEdges.js";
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
  onPointerDown: (event: ReactPointerEvent) => void; arrange: (delta: number) => void; open: () => void;
  /** Connected to the chosen card by a hand-off. */
  linked: boolean; choose: () => void;
}) {
  const modelName = useModelName();
  const activity = view.activity({ kind: "bot", id: bot.id });
  const status = department?.paused ? { text: "Paused", tone: "paused" } : activity.awaitingApproval ? { text: "Waiting for you", tone: "approval" } : activity.working ? { text: "Working", tone: "working" } : activity.queued ? { text: "Queued", tone: "" } : null;
  return <div className="crew-map-card" data-bot-id={bot.id} data-linked={linked ? "" : undefined} onFocus={choose} data-ringed={ringed ? "" : undefined} data-flash={flashing ? "" : undefined} data-dragging={dragging ? "" : undefined}
    tabIndex={0} aria-label={`${bot.name}${chief ? ", Chief of Staff" : ""}${status ? `, ${status.text}` : ""}. Drag to arrange or move. Alt+Up or Down reorders.`}
    onPointerDown={onPointerDown} onClick={open}
    onKeyDown={(event) => { if (event.key === "Enter" && event.target === event.currentTarget) { event.preventDefault(); open(); } if (event.altKey && (event.key === "ArrowUp" || event.key === "ArrowDown")) { event.preventDefault(); event.stopPropagation(); arrange(event.key === "ArrowUp" ? -1 : 1); } }}>
    <div className="flex items-center gap-3">
      <button type="button" className="rounded-full" aria-label={`Show ${bot.name}'s hand-offs`}
        onClick={(event) => { event.stopPropagation(); choose(); }}><BotAvatar bot={bot} size={36} state={avatarState(activity)} /></button>
      <div className="min-w-0 flex-1">
        <strong className="block truncate text-[13px] font-semibold">{bot.name}</strong>
        <span className="block truncate text-[11px] text-muted">{chief ? `Chief of Staff${department ? ` · ${department.name}` : ""}` : bot.role || "Bot"}</span>
      </div>
    </div>
    {mapCardExtras.entries().map((extra) => <Fragment key={extra.id}>{extra.render({ bot, view })}</Fragment>)}
    <div className="crew-map-card-foot">
      <button type="button" className="icon-button" aria-label={`Open chat with ${bot.name}`} title="Open chat"
        onPointerDown={(event) => event.stopPropagation()} onClick={(event) => { event.stopPropagation(); view.select({ kind: "bot", id: bot.id }); setMap(false); }}><MessageSquare size={14} /></button>
      {status && <span className="crew-map-status" data-tone={status.tone}>{status.text}</span>}
      <button type="button" className="crew-map-model" title={`Change ${bot.name}'s model`} aria-label={`Change ${bot.name}'s model: ${modelName(bot.model)}`}
        onPointerDown={(event) => event.stopPropagation()} onClick={(event) => { event.stopPropagation(); view.openSettings({ kind: "bot", id: bot.id }); }}>{modelName(bot.model)}</button>
    </div>
  </div>;
}

/** The team map: departments as tiles on a canvas you pan and zoom, bots as cards you drag between them. */
export function TeamMap({ view, list, announce, live }: { view: CrewView; list: Department[]; announce: (text: string) => void; live: string }) {
  const canvas = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<Point>({ x: 64, y: 48 });
  const [moved, setMoved] = useState<Record<string, Point>>({});
  const [general, setGeneral] = useState<Point | null>(savedGeneral);
  const [drag, setDrag] = useState<{ botId: string; from: string; at: Point; over: string | null } | null>(null);
  const [tagged, setTagged] = useState<string[]>([]);
  const [flash, setFlash] = useState<string[]>([]);
  const [menu, setMenu] = useState<{ id: string; at: Point } | null>(null);
  const [adding, setAdding] = useState(false);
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
      if (over) announce(over === drag?.from ? "Drop to arrange within this department." : `Drop to move to ${list.find((entry) => entry.id === over)?.name ?? "General"}. This changes department membership.`);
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
      if (to === GENERAL) void act(async () => { await api.release([current.id]); await reload(); announce(`${bot?.name} no longer belongs to a department.`); }, view.report);
      else openDialog({ kind: "confirm-move", botId: current.id, to });
    }
  }
  function arrange(tile: (typeof tiles)[number], botId: string, delta: number) {
    if (!tile.department) return;
    const ids = [...tile.department.botIds], index = ids.indexOf(botId), target = index + delta;
    if (index < 0 || target < 0 || target >= ids.length) return;
    [ids[index], ids[target]] = [ids[target]!, ids[index]!];
    const name = view.roster.bots.find((bot) => bot.id === botId)?.name;
    void act(async () => { await api.arrange(tile.department!.id, ids); await reload(); announce(`${name} arranged in ${tile.department!.name}. Department membership is unchanged.`); }, view.report);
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
      if (drag || gesture.current) { gesture.current = null; setDrag(null); announce("Move cancelled. Department membership is unchanged."); }
      else if (menu || adding) { setMenu(null); setAdding(false); }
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

  return <div className="crew-map" role="dialog" aria-modal="true" aria-label="Team map" onKeyDown={keys}>
    <header className="crew-map-head">
      <div className="min-w-0">
        <h1 className="flex items-baseline gap-2 text-[17px] font-semibold tracking-[-0.02em]">Team map<span className="text-xs font-normal text-muted">{count} {count === 1 ? "bot" : "bots"}</span></h1>
        <p className="truncate text-xs text-muted">Your bots, their departments and who leads them.</p>
      </div>
      <div className="relative ml-auto flex items-center gap-2">
        <button className="button" onClick={() => void openGroupChat("everyone", view)} title="The group chat of every department">Open Everyone</button>
        <button className="button" aria-haspopup="dialog" onClick={() => openDialog({ kind: "coordination" })}><Network size={14} />Coordination</button>
        <button className="button" aria-haspopup="menu" aria-expanded={adding} onClick={() => setAdding(!adding)}><Plus size={14} />Add</button>
        {adding && <div role="menu" aria-label="Add" className="crew-menu" style={{ position: "absolute", top: "calc(100% + 4px)", right: 40 }}>
          <button type="button" role="menuitem" onClick={() => { setAdding(false); openDialog({ kind: "create" }); }}>Create department</button>
        </div>}
        <button className="icon-button" aria-label="Close team map" onClick={() => setMap(false)}><X size={16} /></button>
      </div>
    </header>
    <div ref={canvas} tabIndex={-1} className="crew-map-canvas" aria-label="Departments canvas" onWheel={wheel}
      style={{ backgroundSize: `${16 * zoom}px ${16 * zoom}px`, backgroundPosition: `${pan.x}px ${pan.y}px` }}
      onPointerDown={begin("pan", "", pan)} onPointerMove={move} onPointerUp={end} onPointerCancel={end}>
      <div ref={plane} className="crew-map-plane" style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}>
        <EdgeLines edges={edges} plane={plane} zoom={zoom} list={list} revision={JSON.stringify([moved, list.map((entry) => [entry.position, entry.botIds])])} />
        {tiles.map((tile) => <section key={tile.id} data-tile={tile.id} className="crew-map-tile" data-color={tile.department?.color ?? undefined}
          data-over={drag && drag.over === tile.id && drag.from !== tile.id ? "" : undefined} style={{ left: tile.at.x, top: tile.at.y }}
          aria-label={tile.department ? `${tile.department.name} department` : "Bots in no department"}>
          <div className="crew-map-tile-head" tabIndex={0} title="Drag to place. Arrow keys move it; Shift moves farther."
            onPointerDown={begin("tile", tile.id, tile.at)} onKeyDown={tileKeys(tile.id, tile.at)}>
            {tile.department?.color && <span className="crew-dept-dot" data-color={tile.department.color} aria-hidden="true" />}
            <h2 className="min-w-0 flex-1 truncate">{tile.department?.name ?? "General"}</h2>
            <span className="text-[11px] text-muted">{tile.bots.length}</span>
            {tile.department && <button type="button" className="icon-button" aria-label={`Manage ${tile.department.name} department`} aria-haspopup="menu"
              onPointerDown={(event) => event.stopPropagation()}
              onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu({ id: tile.department!.id, at: { x: box.left, y: box.bottom + 4 } }); }}><MoreHorizontal size={14} /></button>}
          </div>
          <div className="crew-map-cards">
            {tile.bots.length ? tile.bots.map((bot) => <BotCard key={bot.id} bot={bot} department={tile.department} chief={tile.department?.chiefId === bot.id} view={view}
              ringed={tagged.includes(bot.id)} flashing={flash.includes(bot.id)} dragging={drag?.botId === bot.id}
              onPointerDown={(event) => { begin("card", bot.id, { x: 0, y: 0 })(event); setDrag({ botId: bot.id, from: tile.id, at: { x: event.clientX, y: event.clientY }, over: tile.id }); }}
              arrange={(delta) => arrange(tile, bot.id, delta)}
              linked={linked.has(bot.id)} choose={() => setChosen(bot.id)}
              open={() => { if (!dragged.current) view.openSettings({ kind: "bot", id: bot.id }); dragged.current = false; }} />)
              : <p className="px-1 py-6 text-center text-xs leading-5 text-muted">{tile.department ? "Drag bots here, or add them from the department menu." : "Every bot belongs to a department."}</p>}
          </div>
        </section>)}
      </div>
      {drag && gesture.current?.moved && <div className="crew-map-ghost" style={{ left: drag.at.x, top: drag.at.y }} aria-hidden="true">
        {view.roster.bots.find((bot) => bot.id === drag.botId)?.name}
      </div>}
    </div>
    <p className="crew-map-hint">Drag within a department to arrange · Drop in another to move · Scroll to pan</p>
    <p className="sr-only" aria-live="polite">{live}</p>
    <div className="crew-map-zoom" role="group" aria-label="Zoom">
      <button className="icon-button" aria-label="Zoom out" onClick={() => zoomAt(1 / 1.2)}><Minus size={14} /></button>
      <button className="crew-map-zoom-value" aria-label="Fit departments to view (0)" title="Fit departments to view (0)" onClick={fit}>{Math.round(zoom * 100)}%</button>
      <button className="icon-button" aria-label="Zoom in" onClick={() => zoomAt(1.2)}><Plus size={14} /></button>
    </div>
    <HandOffFooter edges={edges} bots={view.roster.bots} view={view} />
    <MapComposer bots={view.roster.bots} departments={list} tagged={setTagged} report={view.report} sent={(ids) => { setFlash(ids); setTagged([]); announce(`Sent to ${ids.length} ${ids.length === 1 ? "bot" : "bots"}.`); }} />
    {menu && menuOf && <DepartmentMenu view={view} department={menuOf} index={list.indexOf(menuOf)} list={list} at={menu.at} close={closeMenu} />}
  </div>;
}
