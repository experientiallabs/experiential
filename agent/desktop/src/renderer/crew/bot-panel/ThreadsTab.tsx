import { useRef, useState, type KeyboardEvent } from "react";
import { MoreHorizontal, Plus } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { ChatMenu, type MenuAction } from "../ChatMenu.js";
import { IconButton } from "../../ui/index.js";
import { sameChat, shortTime, useCrewShell, type CrewChatStatus } from "../shell.js";
import { isSnoozed, metaOf } from "../sidebar/folders.js";
import { useCrewView } from "../view.js";
import { BulkBar } from "./BulkBar.js";
import { useRowLines } from "../features/rows/store.js";
import type { RowLine } from "../../../crew-rows.js";
import { t, useT } from "../locales/use-locale.js";
import { botThreads, filterThreads, olderThan30Days, rangeSelect, unselectableReason, type ThreadRow } from "./model.js";

function RenameField({ row, done }: { row: ThreadRow; done: () => void }) {
  const t = useT();
  const shell = useCrewShell();
  const [title, setTitle] = useState(row.title);
  function save() {
    const next = title.trim();
    done();
    if (next && next !== row.title) void shell.run(() => window.desktop.crew.renameThread(row.chat, next));
  }
  function keys(event: KeyboardEvent<HTMLInputElement>) {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "Enter") { event.preventDefault(); save(); }
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); done(); }
  }
  return <input className="crew-bp-rename" aria-label={t("shellui.threads.renameNamed", { name: row.title })} value={title} maxLength={80} autoFocus
    onFocus={(event) => event.currentTarget.select()} onChange={(event) => setTitle(event.target.value)} onKeyDown={keys} onBlur={save} />;
}

/** A row's own state: the main conversation's alone, not the bot's (which counts every thread). */
const ownStatus = (shell: ReturnType<typeof useCrewShell>, bot: CrewBot, row: ThreadRow) =>
  shell.status(row.main ? { kind: "bot", id: bot.id, thread: bot.conversationId } : row.chat);
const running = (status: CrewChatStatus) => status.working || status.queued || status.awaitingApproval || status.waiting > 0;
const stateText = (status: CrewChatStatus, row: ThreadRow) =>
  status.awaitingApproval ? t("shellui.threads.needsApproval") : status.working ? t("shellui.inbox.status.working") : status.waiting ? t("shellui.inbox.status.waiting") : shortTime(row.updatedAt || null);

function Row({ bot, row, snoozed, line }: { bot: CrewBot; row: ThreadRow; snoozed: boolean; line?: RowLine }) {
  const t = useT();
  const shell = useCrewShell();
  const view = useCrewView();
  const [menu, setMenu] = useState<{ left: number; top: number; right: number; bottom: number } | null>(null);
  const [renaming, setRenaming] = useState(false);
  const status = ownStatus(shell, bot, row);
  const crew = window.desktop.crew;
  const actions: MenuAction[] = [
    { id: "rename", label: t("shellui.threads.rename"), run: () => setRenaming(true) },
    { id: "main", label: t("shellui.threads.setMain"), run: () => void shell.run(() => crew.setMainThread(row.chat)) },
    { id: "regenerate", label: t("roster.thread.regenerate"), run: () => void shell.run(() => crew.nameThreads([row.chat])) },
    ...(snoozed ? [{ id: "unsnooze", label: t("shellui.threads.unsnooze"), run: () => void shell.run(() => crew.setThreadMeta(row.chat, { snooze: null })) }] : []),
    { id: "archive", label: row.archived ? t("shellui.threads.unarchive") : t("shellui.settings.row.archive"), run: () => void shell.run(() => crew.archiveThread(row.chat, !row.archived)) },
    { id: "delete", label: t("shellui.settings.row.delete"), danger: true, separated: true, run: () => void shell.run(async () => {
      if (await crew.deleteThread(row.chat) && sameChat(view.selected, row.chat)) view.select({ kind: "bot", id: bot.id });
    }) },
  ];
  return <li className="crew-bp-thread">
    {renaming ? <RenameField row={row} done={() => setRenaming(false)} />
      : <button type="button" className="crew-bp-row" aria-current={sameChat(view.selected, row.chat) ? "page" : undefined} onClick={() => view.select(row.chat)}
        aria-description={line ? (line.from === "you" ? t("roster.row.you", { text: line.text }) : line.text) : undefined}>
        <span className="crew-bp-row-copy">
          <span className="crew-bp-row-title">{row.title}</span>
          {/* Drawn from an attribute, like the sidebar's last line: the words stay the transcript's own. */}
          {line && <span className="crew-bp-row-line" data-line={line.from === "you" ? t("roster.row.you", { text: line.text }) : line.text} />}
        </span>
        {status.working && <span className="crew-bp-dot" aria-hidden="true" />}
        <span className="crew-bp-row-meta">{stateText(status, row)}</span>
      </button>}
    {!row.main && !renaming && <IconButton className="crew-bp-row-more" label={t("shellui.threads.moreFor", { name: row.title })} aria-haspopup="menu" aria-expanded={!!menu}
      icon={<MoreHorizontal size={14} />}
      onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu({ left: box.left, top: box.top, right: box.right, bottom: box.bottom }); }} />}
    {menu && <ChatMenu label={t("crew.sidebar.actions", { name: row.title })} at={menu} align="end" actions={actions} close={() => setMenu(null)} />}
  </li>;
}

/** A row while picking threads: a checkbox named by the title; main and running threads say why they cannot be picked. */
function PickRow({ row, checked, reason, toggle }: { row: ThreadRow; checked: boolean; reason: string | null; toggle(shift: boolean): void }) {
  const t = useT();
  const shell = useCrewShell();
  return <li className="crew-bp-thread">
    <label className="crew-bp-row crew-bp-pick" title={reason ?? undefined} data-disabled={reason ? "" : undefined}>
      <input type="checkbox" className="ui-check-box" aria-label={row.title} checked={checked} disabled={!!reason}
        onChange={(event) => { const native = event.nativeEvent as Partial<MouseEvent>; toggle(!!native.shiftKey); }} />
      <span className="crew-bp-row-title">{row.title}</span>
      <span className="crew-bp-row-meta">{reason && !row.main ? t("shellui.threads.running") : stateText(shell.status(row.chat), row)}</span>
    </label>
  </li>;
}

/** The bot's conversations: search, New thread, bulk selection, the main thread then threads newest first; snoozed and archived folded. */
export function ThreadsTab({ bot }: { bot: CrewBot }) {
  const t = useT();
  const shell = useCrewShell();
  const view = useCrewView();
  const [query, setQuery] = useState("");
  const [showArchived, setShowArchived] = useState(false);
  const [showSnoozed, setShowSnoozed] = useState(false);
  const [showDone, setShowDone] = useState(false);
  const [selecting, setSelecting] = useState(false);
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const anchor = useRef<string | null>(null);
  const now = Date.now();
  const lines = useRowLines();
  const { open, archived } = botThreads(bot, view.state.conversations);
  const snoozedOf = (row: ThreadRow) => !row.main && isSnoozed(metaOf(bot, row.conversationId).snooze, row.updatedAt, now);
  const searched = filterThreads(open, query);
  const doneOf = (row: ThreadRow) => !row.main && metaOf(bot, row.conversationId).done === true;
  const rows = searched.filter((row) => !snoozedOf(row) && !doneOf(row)), snoozed = searched.filter((row) => snoozedOf(row) && !doneOf(row)), done = searched.filter(doneOf), hidden = filterThreads(archived, query);
  const searching = !!query.trim();
  const archivedShown = showArchived || searching;
  const all = [...rows, ...(showSnoozed || searching ? snoozed : []), ...(showDone || searching ? done : []), ...(archivedShown ? hidden : [])];
  const reasonOf = (row: ThreadRow) => unselectableReason(row, running(ownStatus(shell, bot, row)));
  const selectable = (id: string) => { const row = [...open, ...archived].find((entry) => entry.conversationId === id); return !!row && !reasonOf(row); };
  const pickedRows = [...open, ...archived].filter((row) => picked.has(row.conversationId) && !reasonOf(row));

  function keys(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === "Escape" && query) { event.preventDefault(); event.stopPropagation(); setQuery(""); }
  }
  function toggle(id: string, shift: boolean) {
    setPicked((current) => rangeSelect(all.map((row) => row.conversationId), current, shift ? anchor.current : null, id, selectable));
    anchor.current = id;
  }
  const pick = (list: ThreadRow[]) => setPicked(new Set(list.filter((row) => !reasonOf(row)).map((row) => row.conversationId)));
  const stop = () => { setSelecting(false); setPicked(new Set()); anchor.current = null; };
  const list = (items: ThreadRow[], label: string, isSnoozedList = false) => <ul className="crew-bp-list" aria-label={label}>
    {items.map((row) => selecting
      ? <PickRow key={row.conversationId} row={row} checked={picked.has(row.conversationId)} reason={reasonOf(row)} toggle={(shift) => toggle(row.conversationId, shift)} />
      : <Row key={row.conversationId} bot={bot} row={row} snoozed={isSnoozedList} line={lines[row.conversationId]} />)}
  </ul>;
  // Threads at work (or waiting to) first, then the rest, each under its own count.
  const working = rows.filter((row) => running(ownStatus(shell, bot, row))), recent = rows.filter((row) => !running(ownStatus(shell, bot, row)));
  const group = (items: ThreadRow[], label: string) => items.length > 0 && <section className="crew-bp-group" aria-label={label}>
    <h3 className="crew-bp-group-label">{label}</h3>
    {list(items, label)}
  </section>;

  return <div className="crew-bp-stack">
    <div className="crew-bp-toolbar">
      <input type="search" className="crew-bp-search" placeholder={t("shellui.threads.search")} aria-label={t("shellui.threads.searchNamed", { name: bot.name })}
        value={query} onChange={(event) => setQuery(event.target.value)} onKeyDown={keys} />
      <IconButton label={t("shellui.threads.new")} icon={<Plus size={15} />} onClick={() => void shell.newThread(bot.id)} />
    </div>
    {selecting ? <BulkBar bot={bot} chats={pickedRows.map((row) => row.chat)} cancel={stop} done={() => setPicked(new Set())} pickers={[
      { id: "all", label: t("shellui.threads.selectAll"), run: () => pick([...rows, ...snoozed]) },
      { id: "older", label: t("shellui.threads.older"), run: () => { pick([...open, ...archived].filter((row) => olderThan30Days(row, now))); setShowArchived(true); setShowSnoozed(true); } },
      { id: "archived", label: t("shellui.threads.archived"), run: () => { pick(archived); setShowArchived(true); } },
      { id: "clear", label: t("shellui.common.clear"), separated: true, run: () => setPicked(new Set()) },
    ]} /> : open.length + archived.length > 1 && <button type="button" className="crew-bp-toggle" onClick={() => setSelecting(true)}>{t("shellui.threads.select")}</button>}
    {/* Selecting is for several threads: with one there is nothing to pick between. */}
    {rows.length ? <>{group(working, t("roster.threads.working", { count: working.length }))}{group(recent, t("roster.threads.recent", { count: recent.length }))}</> : <p className="crew-bp-empty">{searching ? t("shellui.threads.noMatch", { query: query.trim() }) : t("shellui.threads.none")}</p>}
    {snoozed.length > 0 && <>
      {!searching && <button type="button" className="crew-bp-toggle" aria-expanded={showSnoozed} onClick={() => setShowSnoozed((value) => !value)}>
        {showSnoozed ? t("shellui.threads.hideSnoozed") : t("shellui.threads.showSnoozed")}</button>}
      {(showSnoozed || searching) && list(snoozed, t("shellui.threads.snoozed"), true)}
    </>}
    {done.length > 0 && <>
      {!searching && <button type="button" className="crew-bp-toggle" aria-expanded={showDone} onClick={() => setShowDone((value) => !value)}>
        {showDone ? t("chatActions.hideDone") : t("chatActions.showDone", { count: done.length })}</button>}
      {(showDone || searching) && list(done, t("chatActions.doneList"))}
    </>}
    {hidden.length > 0 && <>
      {/* While searching, archived matches show without the toggle. */}
      {!searching && <button type="button" className="crew-bp-toggle" aria-expanded={showArchived} onClick={() => setShowArchived((value) => !value)}>
        {showArchived ? t("shellui.threads.hideArchived") : t("shellui.threads.showArchivedPlain")}</button>}
      {archivedShown && list(hidden, t("shellui.threads.archivedList"))}
    </>}
  </div>;
}
