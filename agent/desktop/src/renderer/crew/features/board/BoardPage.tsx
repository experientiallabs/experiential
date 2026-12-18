import { useCallback, useEffect, useRef, useState, type DragEvent, type KeyboardEvent, type MouseEvent } from "react";
import { ChevronLeft, ChevronRight, MoreHorizontal, Plus } from "lucide-react";
import type { CrewRoster } from "../../../../shared.js";
import { BOARD_STATUS_LABELS, BOARD_STATUSES, canMove, column, type BoardCard, type BoardStatus } from "../../../../main/crew-features/board-model.js";
import { BotAvatar } from "../../Avatar.js";
import { ChatMenu, type MenuAction } from "../../ChatMenu.js";
import type { CrewView } from "../../slots/types.js";
import { CardDialog, NewCardDialog } from "./CardDialog.js";
import { CatchUpDialog } from "./CatchUpDialog.js";
import { PageFrame } from "./PageFrame.js";
import { DispatchPauseNote } from "./DispatchPause.js";
import { boardApi, problemText, shortDate, useBoardCards, useBoardPage } from "./state.js";

const DRAG_TYPE = "application/x-crew-board-card";
/** Below this page width, Done and Later fold into narrow strips unless opened. */
const FOLD_BELOW = 1400;
/** Below this page width, the columns stack. */
const STACK_BELOW = 720;
const FOLDABLE: readonly BoardStatus[] = ["done", "later"];
const FOLD_KEY = "crew-board-folds";

function savedFolds(): Partial<Record<BoardStatus, boolean>> {
  try { return JSON.parse(localStorage.getItem(FOLD_KEY) ?? "{}") as Partial<Record<BoardStatus, boolean>>; } catch { return {}; }
}

/** The line under a card: owner, channel, due date, and what is happening to it. */
function CardMeta({ card, roster, now }: { card: BoardCard; roster: CrewRoster; now: number }) {
  const owner = roster.bots.find((bot) => bot.id === card.ownerId);
  const channel = roster.channels.find((entry) => entry.id === card.channelId);
  const note = card.run ? { text: "Working", tone: "working" }
    : card.retryAt && card.retryAt > now && card.status === "todo" ? { text: "Trying again soon", tone: "muted" }
    : card.status === "later" && card.laterUntil ? { text: `Back ${shortDate(card.laterUntil)}`, tone: "muted" }
    : card.dueAt && card.status !== "done" ? { text: `Due ${shortDate(card.dueAt)}`, tone: card.dueAt < now ? "problem" : "muted" } : null;
  return <span className="board-card-meta">
    {owner ? <><BotAvatar bot={owner} size={18} state={card.run ? "working" : undefined} /><span className="truncate">{owner.name}</span></> : <span>No owner</span>}
    {channel && <span className="truncate">#{channel.name}</span>}
    {note && <span className="ml-auto shrink-0" data-tone={note.tone}>{note.text}</span>}
  </span>;
}

/** The Board page over the chat area: columns of cards, filters, drag and drop and keyboard moves. */
export function BoardPage({ view }: { view: CrewView }) {
  const at = useBoardPage();
  const cards = useBoardCards();
  const { roster } = view;
  const [ownerFilter, setOwnerFilter] = useState(at.ownerId ?? "");
  const [channelFilter, setChannelFilter] = useState(at.channelId ?? "");
  const [openCard, setOpenCard] = useState<string | null>(at.cardId ?? null);
  const [adding, setAdding] = useState<BoardStatus | null>(null);
  const [catchingUp, setCatchingUp] = useState(false);
  const [folds, setFolds] = useState(savedFolds);
  const [dragging, setDragging] = useState<BoardCard | null>(null);
  const [drop, setDrop] = useState<{ status: BoardStatus; index: number } | null>(null);
  const [menu, setMenu] = useState<{ card: BoardCard; at: { x: number; y: number } } | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const columnsRef = useRef<HTMLDivElement>(null);
  const refocus = useRef<string | null>(null);
  /** The card being dragged, set synchronously in dragstart (state arrives a tick later). */
  const dragged = useRef<BoardCard | null>(null);
  const closeMenu = useCallback(() => setMenu(null), []);
  const now = Date.now();

  // A keyboard move keeps the card focused in its new place.
  useEffect(() => {
    if (!refocus.current) return;
    columnsRef.current?.querySelector<HTMLElement>(`[data-card="${refocus.current}"]`)?.focus();
    refocus.current = null;
  }, [cards]);

  const visible = (cards ?? []).filter((card) => (!ownerFilter || (ownerFilter === "none" ? !card.ownerId : card.ownerId === ownerFilter))
    && (!channelFilter || card.channelId === channelFilter));
  const columns = BOARD_STATUSES.map((status) => ({ status, cards: column(visible, status) }));
  const current = cards?.find((card) => card.id === openCard);
  const toggleFold = (status: BoardStatus, folded: boolean) => {
    const next = { ...folds, [status]: !folded };
    setFolds(next);
    try { localStorage.setItem(FOLD_KEY, JSON.stringify(next)); } catch { /* a preference only */ }
  };

  async function move(card: BoardCard, status: BoardStatus, index?: number, keyboard = false) {
    if (!canMove(card.status, status)) { view.report(`A card in ${BOARD_STATUS_LABELS[card.status]} cannot move to ${BOARD_STATUS_LABELS[status]}.`); return; }
    // The host counts positions among all of the column's cards; the page may show only some.
    const shown = column(visible, status).filter((entry) => entry.id !== card.id);
    const all = column(cards ?? [], status).filter((entry) => entry.id !== card.id);
    const target = index === undefined ? undefined : index >= shown.length ? all.length : all.findIndex((entry) => entry.id === shown[index]!.id);
    if (keyboard) refocus.current = card.id;
    try {
      await boardApi.move(card.id, status, target);
      setAnnouncement(`${card.title} moved to ${BOARD_STATUS_LABELS[status]}${index !== undefined ? `, position ${index + 1}` : ""}.`);
    } catch (error) { view.report(problemText(error)); }
  }
  /** Alt with an arrow moves the focused card; plain arrows move the focus; Enter opens it. */
  function onCardKey(event: KeyboardEvent<HTMLElement>, card: BoardCard, columnIndex: number, row: number) {
    const list = columns[columnIndex]!.cards;
    const focusAt = (col: number, index: number) => {
      const target = columns[col]?.cards[Math.min(index, (columns[col]?.cards.length ?? 1) - 1)];
      if (target) columnsRef.current?.querySelector<HTMLElement>(`[data-card="${target.id}"]`)?.focus();
    };
    const sideways = (step: 1 | -1) => {
      for (let col = columnIndex + step; col >= 0 && col < columns.length; col += step) if (canMove(card.status, columns[col]!.status)) return columns[col]!.status;
      return null;
    };
    const key = event.key;
    if (key === "Enter" || key === " ") { event.preventDefault(); setOpenCard(card.id); }
    else if (key === "ContextMenu" || (event.shiftKey && key === "F10")) openMenu(event, card);
    else if (event.altKey && (key === "ArrowLeft" || key === "ArrowRight")) {
      event.preventDefault();
      const status = sideways(key === "ArrowLeft" ? -1 : 1);
      if (status) void move(card, status, undefined, true);
    } else if (event.altKey && key === "ArrowUp" && row > 0) { event.preventDefault(); void move(card, card.status, row - 1, true); }
    else if (event.altKey && key === "ArrowDown" && row < list.length - 1) { event.preventDefault(); void move(card, card.status, row + 1, true); }
    else if (key === "ArrowDown") { event.preventDefault(); focusAt(columnIndex, row + 1); }
    else if (key === "ArrowUp") { event.preventDefault(); focusAt(columnIndex, Math.max(0, row - 1)); }
    else if (key === "ArrowRight" || key === "ArrowLeft") {
      event.preventDefault();
      const step = key === "ArrowRight" ? 1 : -1;
      for (let col = columnIndex + step; col >= 0 && col < columns.length; col += step) if (columns[col]!.cards.length) { focusAt(col, row); break; }
    }
  }
  function openMenu(event: MouseEvent | KeyboardEvent, card: BoardCard) {
    event.preventDefault();
    const box = (event.currentTarget as HTMLElement).getBoundingClientRect();
    const pointer = "clientX" in event && event.clientX ? { x: event.clientX, y: event.clientY } : { x: box.right - 8, y: box.bottom };
    setMenu({ card, at: pointer });
  }
  function menuActions(card: BoardCard): MenuAction[] {
    const owner = roster.bots.find((bot) => bot.id === card.ownerId);
    const list = column(visible, card.status), row = list.findIndex((entry) => entry.id === card.id);
    return [
      { id: "open", label: "Open", run: () => setOpenCard(card.id) },
      ...(owner && !card.run && card.status !== "done" ? [{ id: "work", label: `Ask ${owner.name} to work on it`, run: () => void boardApi.work(card.id).catch((error) => view.report(problemText(error))) }] : []),
      ...(row > 0 ? [{ id: "up", label: "Move up", separated: true, run: () => void move(card, card.status, row - 1, true) }] : []),
      ...(row < list.length - 1 ? [{ id: "down", label: "Move down", separated: row === 0, run: () => void move(card, card.status, row + 1, true) }] : []),
      ...BOARD_STATUSES.filter((status) => status !== card.status && canMove(card.status, status)).map((status, index): MenuAction =>
        ({ id: `to-${status}`, label: `Move to ${BOARD_STATUS_LABELS[status]}`, separated: index === 0, run: () => void move(card, status, undefined, true) })),
    ];
  }

  function onDragOver(event: DragEvent<HTMLElement>, status: BoardStatus, list: BoardCard[]) {
    const card = dragged.current;
    if (!card || !event.dataTransfer.types.includes(DRAG_TYPE)) return;
    if (!canMove(card.status, status)) { event.dataTransfer.dropEffect = "none"; return; }
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
    const others = list.filter((entry) => entry.id !== card.id);
    const items = [...event.currentTarget.querySelectorAll<HTMLElement>("[data-card]")].filter((item) => item.dataset.card !== card.id);
    let index = others.length;
    for (const [position, item] of items.entries()) {
      const box = item.getBoundingClientRect();
      if (event.clientY < box.top + box.height / 2) { index = position; break; }
    }
    if (drop?.status !== status || drop.index !== index) setDrop({ status, index });
  }
  function onDrop(event: DragEvent<HTMLElement>, status: BoardStatus) {
    event.preventDefault();
    const card = dragged.current, target = drop;
    dragged.current = null; setDragging(null); setDrop(null);
    if (card && target?.status === status) void move(card, status, target.index);
  }

  const actions = <>
    <select aria-label="Filter by bot" value={ownerFilter} onChange={(event) => setOwnerFilter(event.target.value)}>
      <option value="">All bots</option>
      {roster.bots.map((bot) => <option key={bot.id} value={bot.id}>{bot.name}</option>)}
      <option value="none">No owner</option>
    </select>
    <select aria-label="Filter by channel" value={channelFilter} onChange={(event) => setChannelFilter(event.target.value)}>
      <option value="">All channels</option>
      {roster.channels.map((channel) => <option key={channel.id} value={channel.id}>#{channel.name}</option>)}
    </select>
    <button type="button" className="button" onClick={() => setCatchingUp(true)}>Catch up</button>
    <button type="button" className="button primary board-new" onClick={() => setAdding("todo")}><Plus size={14} />New card</button>
  </>;
  return <PageFrame label="Board" actions={actions} layered={!!(menu || current || adding || catchingUp)}>{(area) => {
    const stacked = area.width < STACK_BELOW;
    const folded = (status: BoardStatus) => FOLDABLE.includes(status) && !stacked && (folds[status] ?? area.width < FOLD_BELOW);
    return <>
      <p className="sr-only" aria-live="polite">{announcement}</p>
      <DispatchPauseNote />
      <div ref={columnsRef} className="board-columns" data-layout={stacked ? "stacked" : "columns"}>
        {columns.map(({ status, cards: list }, columnIndex) => {
          const blocked = !!dragging && !canMove(dragging.status, status);
          const isFolded = folded(status);
          const dropHandlers = {
            onDragOver: (event: DragEvent<HTMLElement>) => onDragOver(event, status, isFolded ? [] : list), onDrop: (event: DragEvent<HTMLElement>) => onDrop(event, status),
            onDragLeave: (event: DragEvent<HTMLElement>) => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setDrop(null); },
          };
          if (isFolded) {
            return <section key={status} className="board-column" data-folded="" aria-label={BOARD_STATUS_LABELS[status]} data-status={status}
              data-blocked={blocked ? "" : undefined} data-drop={drop?.status === status ? "" : undefined} {...dropHandlers}>
              <button type="button" className="board-fold" aria-expanded="false" aria-label={`Show ${BOARD_STATUS_LABELS[status]}, ${list.length} cards`} onClick={() => toggleFold(status, true)}>
                <ChevronLeft size={14} aria-hidden="true" /><span>{BOARD_STATUS_LABELS[status]}</span><span className="board-count">{list.length}</span>
              </button>
            </section>;
          }
          return <section key={status} className="board-column" aria-label={BOARD_STATUS_LABELS[status]} data-status={status} data-blocked={blocked ? "" : undefined} {...dropHandlers}>
            <h2><span>{BOARD_STATUS_LABELS[status]}</span><span className="board-count">{list.length}</span>
              <span className="ml-auto flex items-center">
                {FOLDABLE.includes(status) && !stacked && <button type="button" className="icon-button" aria-label={`Fold ${BOARD_STATUS_LABELS[status]}`} onClick={() => toggleFold(status, false)}><ChevronRight size={14} /></button>}
                <button type="button" className="icon-button" aria-label={`New card in ${BOARD_STATUS_LABELS[status]}`} onClick={() => setAdding(status)}><Plus size={14} /></button>
              </span>
            </h2>
            <ol className="board-cards">
              {list.map((card, row) => <li key={card.id}>
                {drop?.status === status && card.id !== dragging?.id && drop.index === list.filter((entry) => entry.id !== dragging?.id).indexOf(card) && <span className="board-drop" aria-hidden="true" />}
                <div className="board-card" role="button" tabIndex={0} data-card={card.id} draggable data-dragging={dragging?.id === card.id ? "" : undefined}
                  aria-label={card.title} aria-describedby="board-hint"
                  onClick={() => setOpenCard(card.id)} onContextMenu={(event) => openMenu(event, card)} onKeyDown={(event) => onCardKey(event, card, columnIndex, row)}
                  onDragStart={(event) => {
                    event.dataTransfer.setData(DRAG_TYPE, card.id); event.dataTransfer.effectAllowed = "move";
                    // Changing the dragged element inside dragstart cancels the drag in Chromium: mark it a tick later.
                    dragged.current = card; setTimeout(() => { if (dragged.current === card) setDragging(card); }, 0);
                  }}
                  onDragEnd={() => { dragged.current = null; setDragging(null); setDrop(null); }}>
                  <span className="board-card-title">{card.title}</span>
                  {card.detail && <span className="board-card-detail">{card.detail}</span>}
                  <CardMeta card={card} roster={roster} now={now} />
                  <button type="button" className="icon-button board-card-more" aria-label={`${card.title} actions`} aria-haspopup="menu" tabIndex={-1}
                    onClick={(event) => { event.stopPropagation(); openMenu(event, card); }}><MoreHorizontal size={14} /></button>
                </div>
              </li>)}
              {drop?.status === status && drop.index >= list.filter((card) => card.id !== dragging?.id).length && <li aria-hidden="true"><span className="board-drop" /></li>}
            </ol>
          </section>;
        })}
      </div>
      <p id="board-hint" className="sr-only">Enter opens the card. Alt with the arrow keys moves it. Shift F10 lists more moves.</p>
      {cards?.length === 0 && <p className="board-empty">No cards yet. Add one, or ask a bot to put its work on the board.</p>}
      {menu && <ChatMenu label={`${menu.card.title} actions`} at={menu.at} actions={menuActions(menu.card)} close={closeMenu} />}
      {current && <CardDialog key={current.id} card={current} roster={roster} close={() => setOpenCard(null)} />}
      {adding && <NewCardDialog roster={roster} preset={{ status: adding, ownerId: ownerFilter && ownerFilter !== "none" ? ownerFilter : undefined, channelId: channelFilter || undefined }} close={() => setAdding(null)} />}
      {catchingUp && <CatchUpDialog close={() => setCatchingUp(false)} />}
    </>;
  }}</PageFrame>;
}
