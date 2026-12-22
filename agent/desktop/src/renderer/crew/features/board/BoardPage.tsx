import { useCallback, useEffect, useRef, useState, type DragEvent, type KeyboardEvent, type MouseEvent } from "react";
import { ChevronRight, MoreHorizontal, Plus } from "lucide-react";
import type { CrewRoster } from "../../../../shared.js";
import { BOARD_STATUSES, canMove, column, holdOf, type BoardCard, type BoardStatus } from "../../../../main/crew-features/board-model.js";
import { BotAvatar } from "../../Avatar.js";
import type { CrewView } from "../../slots/types.js";
import { arrowStep, Button, EmptyState, IconButton, Menu, rectOf, Select, type Anchor, type MenuEntry } from "../../../ui/index.js";
import { CardDialog, NewCardDialog } from "./CardDialog.js";
import { CatchUpDialog } from "./CatchUpDialog.js";
import { PageShell, useChatArea } from "../../workspace/PageShell.js";
import { DispatchPauseNote } from "./DispatchPause.js";
import { useT } from "../../locales/use-locale.js";
import { boardApi, closeBoard, problemText, shortDate, statusLabel, useBoardCards, useBoardPage } from "./state.js";

const DRAG_TYPE = "application/x-crew-board-card";
/** Below this page width, Done and Later fold into a toolbar button each unless opened. */
const FOLD_BELOW = 1400;
/** Below this page width, the columns stack. */
const STACK_BELOW = 720;
const FOLDABLE: readonly BoardStatus[] = ["done", "later"];
const FOLD_KEY = "crew-board-folds";

function savedFolds(): Partial<Record<BoardStatus, boolean>> {
  try { return JSON.parse(localStorage.getItem(FOLD_KEY) ?? "{}") as Partial<Record<BoardStatus, boolean>>; } catch { return {}; }
}

/** The line under a card: owner, channel, due date, and what is happening to it. */
function CardMeta({ card, roster, now, cards }: { card: BoardCard; roster: CrewRoster; now: number; cards: readonly BoardCard[] }) {
  const t = useT();
  const hold = card.status === "done" || card.run ? null : holdOf(card, cards);
  const owner = roster.bots.find((bot) => bot.id === card.ownerId);
  const channel = roster.channels.find((entry) => entry.id === card.channelId);
  const note = card.run ? { text: t("run.running"), tone: "working" }
    : hold ? { text: t(hold.kind === "blocked" ? "teams.board.blockedBy" : "teams.board.waitingFor", { title: hold.card.title }), tone: hold.kind === "blocked" ? "problem" : "muted" }
    : card.retryAt && card.retryAt > now && card.status === "todo" ? { text: t("teams.board.retrySoon"), tone: "muted" }
    : card.status === "later" && card.laterUntil ? { text: t("teams.board.back", { date: shortDate(card.laterUntil) }), tone: "muted" }
    : card.dueAt && card.status !== "done" ? { text: t("teams.board.due", { date: shortDate(card.dueAt) }), tone: card.dueAt < now ? "problem" : "muted" } : null;
  return <span className="board-card-meta">
    {owner ? <><BotAvatar bot={owner} size={20} state={card.run ? "working" : undefined} /><span className="truncate">{owner.name}</span></> : <span>{t("teams.board.nobody")}</span>}
    {channel && <span className="truncate">#{channel.name}</span>}
    {note && <span className="ms-auto shrink-0" data-tone={note.tone}>{note.text}</span>}
  </span>;
}

/** The Board page over the chat area: columns of cards, filters, drag and drop and keyboard moves. */
export function BoardPage({ view }: { view: CrewView }) {
  const t = useT();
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
  const [menu, setMenu] = useState<{ card: BoardCard; at: Anchor } | null>(null);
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
    if (!canMove(card.status, status)) { view.report(t("teams.board.badMove", { from: statusLabel(card.status), to: statusLabel(status) })); return; }
    // The host counts positions among all of the column's cards; the page may show only some.
    const shown = column(visible, status).filter((entry) => entry.id !== card.id);
    const all = column(cards ?? [], status).filter((entry) => entry.id !== card.id);
    const target = index === undefined ? undefined : index >= shown.length ? all.length : all.findIndex((entry) => entry.id === shown[index]!.id);
    if (keyboard) refocus.current = card.id;
    try {
      await boardApi.move(card.id, status, target);
      setAnnouncement(index !== undefined ? t("teams.board.movedAt", { title: card.title, status: statusLabel(status), position: index + 1 }) : t("teams.board.moved", { title: card.title, status: statusLabel(status) }));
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
      const status = sideways(arrowStep(event) as 1 | -1);
      if (status) void move(card, status, undefined, true);
    } else if (event.altKey && key === "ArrowUp" && row > 0) { event.preventDefault(); void move(card, card.status, row - 1, true); }
    else if (event.altKey && key === "ArrowDown" && row < list.length - 1) { event.preventDefault(); void move(card, card.status, row + 1, true); }
    else if (key === "ArrowDown") { event.preventDefault(); focusAt(columnIndex, row + 1); }
    else if (key === "ArrowUp") { event.preventDefault(); focusAt(columnIndex, Math.max(0, row - 1)); }
    else if (key === "ArrowRight" || key === "ArrowLeft") {
      event.preventDefault();
      const step = arrowStep(event);
      for (let col = columnIndex + step; col >= 0 && col < columns.length; col += step) if (columns[col]!.cards.length) { focusAt(col, row); break; }
    }
  }
  /** A right click opens the menu at the pointer; the "..." button and the menu key open it below the card's corner, clear of its text. */
  function openMenu(event: MouseEvent | KeyboardEvent, card: BoardCard, fromButton = false) {
    event.preventDefault();
    const pointer = !fromButton && "clientX" in event && event.clientX ? { x: event.clientX, y: event.clientY } : null;
    const target = (event.currentTarget as HTMLElement).closest<HTMLElement>("[data-card]") ?? event.currentTarget as HTMLElement;
    setMenu({ card, at: pointer ?? rectOf(target) });
  }
  function menuEntries(card: BoardCard): MenuEntry[] {
    const owner = roster.bots.find((bot) => bot.id === card.ownerId);
    const list = column(visible, card.status), row = list.findIndex((entry) => entry.id === card.id);
    const moves = BOARD_STATUSES.filter((status) => status !== card.status && canMove(card.status, status));
    return [
      { id: "open", label: t("teams.board.open"), run: () => setOpenCard(card.id) },
      ...(owner && !card.run && card.status !== "done" ? [{ id: "work", label: t("teams.board.askWork", { name: owner.name }), run: () => void boardApi.work(card.id).catch((error) => view.report(problemText(error))) }] : []),
      ...(row > 0 || row < list.length - 1 ? [{ kind: "separator" as const, id: "order" }] : []),
      ...(row > 0 ? [{ id: "up", label: t("teams.dept.menu.moveUp"), run: () => void move(card, card.status, row - 1, true) }] : []),
      ...(row < list.length - 1 ? [{ id: "down", label: t("teams.dept.menu.moveDown"), run: () => void move(card, card.status, row + 1, true) }] : []),
      ...(moves.length ? [{ kind: "separator" as const, id: "columns" }] : []),
      ...moves.map((status): MenuEntry => ({ id: `to-${status}`, label: t("teams.board.moveTo", { status: statusLabel(status) }), run: () => void move(card, status, undefined, true) })),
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

  const area = useChatArea();
  const width = area?.width ?? 1200;
  const stacked = width < STACK_BELOW;
  const folded = (status: BoardStatus) => FOLDABLE.includes(status) && !stacked && (folds[status] ?? width < FOLD_BELOW);
  const dropHandlersFor = (status: BoardStatus, list: BoardCard[]) => ({
    onDragOver: (event: DragEvent<HTMLElement>) => onDragOver(event, status, list), onDrop: (event: DragEvent<HTMLElement>) => onDrop(event, status),
    onDragLeave: (event: DragEvent<HTMLElement>) => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setDrop(null); },
  });
  const tools = <>
    <Select variant="chip" label={t("teams.board.filterBot")} value={ownerFilter} onChange={setOwnerFilter}
      options={[{ value: "", label: t("teams.board.allBots") }, ...roster.bots.map((bot) => ({ value: bot.id, label: bot.name })), { value: "none", label: t("teams.board.noOwner") }]} />
    <Select variant="chip" label={t("teams.board.filterChannel")} value={channelFilter} onChange={setChannelFilter}
      options={[{ value: "", label: t("teams.board.allChannels") }, ...roster.channels.map((channel) => ({ value: channel.id, label: `#${channel.name}` }))]} />
  </>;
  // A folded column is a text button in the toolbar ("Done 3 >"): it opens the column and still takes a dropped card.
  const foldedButtons = columns.filter(({ status }) => folded(status)).map(({ status, cards: list }) =>
    <button key={status} type="button" className="board-folded" aria-label={t("teams.board.showColumn", { status: statusLabel(status), count: list.length })}
      data-blocked={dragging && !canMove(dragging.status, status) ? "" : undefined} data-drop={drop?.status === status ? "" : undefined}
      onClick={() => toggleFold(status, true)} {...dropHandlersFor(status, [])}>
      <span>{statusLabel(status)}</span><span className="board-count">{list.length}</span><ChevronRight size={14} aria-hidden="true" />
    </button>);
  const actions = <>
    {foldedButtons}
    <Button size="sm" onClick={() => setCatchingUp(true)}>{t("teams.board.catchUp")}</Button>
    <Button size="sm" variant="primary" icon={<Plus size={14} />} onClick={() => setAdding("todo")}>{t("teams.board.newCard")}</Button>
  </>;
  return <PageShell title={t("teams.board.title")} tools={tools} actions={actions} width="full" scroll={false} close={closeBoard} chat={view.selected}
    layered={!!(menu || current || adding || catchingUp)} notice={<DispatchPauseNote />}>
    <p className="sr-only" aria-live="polite">{announcement}</p>
    {/* An empty board says so above its columns, where the eye starts, not under them. */}
    {cards?.length === 0 && <div className="board-empty"><EmptyState>{t("teams.board.empty")}</EmptyState></div>}
    <div ref={columnsRef} className="board-columns" data-layout={stacked ? "stacked" : "columns"}>
      {columns.filter(({ status }) => !folded(status)).map(({ status, cards: list }) => {
        const columnIndex = columns.findIndex((entry) => entry.status === status);
        const blocked = !!dragging && !canMove(dragging.status, status);
        return <section key={status} className="board-column" aria-label={statusLabel(status)} data-status={status} data-blocked={blocked ? "" : undefined}
          data-drop={drop?.status === status ? "" : undefined} {...dropHandlersFor(status, list)}>
          <h2><span>{statusLabel(status)}</span><span className="board-count">{list.length}</span>
            <span className="ms-auto flex items-center">
              {FOLDABLE.includes(status) && !stacked && <IconButton size={24} label={t("teams.board.fold", { status: statusLabel(status) })} icon={<ChevronRight size={14} />} onClick={() => toggleFold(status, false)} />}
              <IconButton size={24} label={t("teams.board.newCardIn", { status: statusLabel(status) })} icon={<Plus size={14} />} onClick={() => setAdding(status)} />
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
                {card.labels.length > 0 && <span className="board-labels">{card.labels.map((label) => <span key={label} className="board-label">{label}</span>)}</span>}
                <CardMeta card={card} roster={roster} now={now} cards={cards ?? []} />
                <IconButton size={24} className="board-card-more" label={t("teams.board.cardActions", { title: card.title })} aria-haspopup="menu" tabIndex={-1}
                  icon={<MoreHorizontal size={14} />} onClick={(event) => { event.stopPropagation(); openMenu(event, card, true); }} />
              </div>
            </li>)}
            {drop?.status === status && drop.index >= list.filter((card) => card.id !== dragging?.id).length && <li aria-hidden="true"><span className="board-drop" /></li>}
          </ol>
        </section>;
      })}
    </div>
    <p id="board-hint" className="sr-only">{t("teams.board.hint")}</p>
    {menu && <Menu label={t("teams.board.cardActions", { title: menu.card.title })} anchor={menu.at} align="end" entries={menuEntries(menu.card)} close={closeMenu} />}
    {current && <CardDialog key={current.id} card={current} cards={cards ?? []} roster={roster} close={() => setOpenCard(null)} />}
    {adding && <NewCardDialog roster={roster} cards={cards ?? []} preset={{ status: adding, ownerId: ownerFilter && ownerFilter !== "none" ? ownerFilter : undefined, channelId: channelFilter || undefined }} close={() => setAdding(null)} />}
    {catchingUp && <CatchUpDialog close={() => setCatchingUp(false)} />}
  </PageShell>;
}
