import { useRef, useState, type KeyboardEvent } from "react";
import { MoreHorizontal, Plus } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { ChatMenu, type MenuAction } from "../ChatMenu.js";
import { sameChat, shortTime, useCrewShell, type CrewChatStatus } from "../shell.js";
import { isSnoozed, metaOf } from "../sidebar/folders.js";
import { useCrewView } from "../view.js";
import { BulkBar } from "./BulkBar.js";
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

const running = (status: CrewChatStatus) => status.working || status.queued || status.awaitingApproval || status.waiting > 0;
const stateText = (status: CrewChatStatus, row: ThreadRow) =>
  status.awaitingApproval ? t("shellui.threads.needsApproval") : status.working ? t("shellui.inbox.status.working") : status.waiting ? t("shellui.inbox.status.waiting") : shortTime(row.updatedAt || null);

function Row({ bot, row, snoozed }: { bot: CrewBot; row: ThreadRow; snoozed: boolean }) {
  const t = useT();
  const shell = useCrewShell();
  const view = useCrewView();
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [renaming, setRenaming] = useState(false);
  const status = shell.status(row.chat);
  const crew = window.desktop.crew;
  const actions: MenuAction[] = [
    { id: "rename", label: t("shellui.threads.rename"), run: () => setRenaming(true) },
    { id: "main", label: t("shellui.threads.setMain"), run: () => void shell.run(() => crew.setMainThread(row.chat)) },
    ...(snoozed ? [{ id: "unsnooze", label: t("shellui.threads.unsnooze"), run: () => void shell.run(() => crew.setThreadMeta(row.chat, { snooze: null })) }] : []),
    { id: "archive", label: row.archived ? t("shellui.threads.unarchive") : t("shellui.settings.row.archive"), run: () => void shell.run(() => crew.archiveThread(row.chat, !row.archived)) },
    { id: "delete", label: t("shellui.settings.row.delete"), danger: true, separated: true, run: () => void shell.run(async () => {
      if (await crew.deleteThread(row.chat) && sameChat(view.selected, row.chat)) view.select({ kind: "bot", id: bot.id });
    }) },
  ];
  return <li className="crew-bp-thread">
    {renaming ? <RenameField row={row} done={() => setRenaming(false)} />
      : <button type="button" className="crew-bp-row" aria-current={sameChat(view.selected, row.chat) ? "page" : undefined} onClick={() => view.select(row.chat)}>
        <span className="crew-bp-row-title">{row.title}</span>
        {status.working && <span className="crew-bp-dot" aria-hidden="true" />}
        <span className="crew-bp-row-meta">{stateText(status, row)}</span>
      </button>}
    {!row.main && !renaming && <button type="button" className="icon-button crew-bp-row-more" aria-label={t("shellui.threads.moreFor", { name: row.title })} aria-haspopup="menu"
      onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu({ x: box.left - 150, y: box.bottom + 4 }); }}>
      <MoreHorizontal size={14} /></button>}
    {menu && <ChatMenu label={t("crew.sidebar.actions", { name: row.title })} at={menu} actions={actions} close={() => setMenu(null)} />}
  </li>;
}

/** A row while picking threads: a checkbox named by the title; main and running threads say why they cannot be picked. */
function PickRow({ row, checked, reason, toggle }: { row: ThreadRow; checked: boolean; reason: string | null; toggle(shift: boolean): void }) {
  const t = useT();
  const shell = useCrewShell();
  return <li className="crew-bp-thread">
    <label className="crew-bp-row crew-bp-pick" title={reason ?? undefined} data-disabled={reason ? "" : undefined}>
      <input type="checkbox" aria-label={row.title} checked={checked} disabled={!!reason}
        onChange={(event) => { const native = event.nativeEvent as Partial<MouseEvent>; toggle(!!native.shiftKey); }} />
      <span className="crew-bp-row-title">{row.title}</span>
      <span className="crew-bp-row-meta">{reason ? (row.main ? t("shellui.threads.main") : t("shellui.threads.running")) : stateText(shell.status(row.chat), row)}</span>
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
  const [selecting, setSelecting] = useState(false);
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const anchor = useRef<string | null>(null);
  const now = Date.now();
  const { open, archived } = botThreads(bot, view.state.conversations);
  const snoozedOf = (row: ThreadRow) => !row.main && isSnoozed(metaOf(bot, row.conversationId).snooze, row.updatedAt, now);
  const searched = filterThreads(open, query);
  const rows = searched.filter((row) => !snoozedOf(row)), snoozed = searched.filter(snoozedOf), hidden = filterThreads(archived, query);
  const searching = !!query.trim();
  const archivedShown = showArchived || searching;
  const all = [...rows, ...(showSnoozed || searching ? snoozed : []), ...(archivedShown ? hidden : [])];
  const reasonOf = (row: ThreadRow) => unselectableReason(row, running(shell.status(row.chat)));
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
      : <Row key={row.conversationId} bot={bot} row={row} snoozed={isSnoozedList} />)}
  </ul>;

  return <div className="crew-bp-stack">
    <div className="crew-bp-toolbar">
      <input type="search" className="crew-bp-search" placeholder={t("shellui.threads.search")} aria-label={t("shellui.threads.searchNamed", { name: bot.name })}
        value={query} onChange={(event) => setQuery(event.target.value)} onKeyDown={keys} />
      <button type="button" className="button" onClick={() => void shell.newThread(bot.id)}><Plus size={13} />{t("shellui.threads.new")}</button>
    </div>
    {selecting ? <div className="crew-bp-chips" role="group" aria-label={t("shellui.threads.pick")}>
      <button type="button" className="crew-bp-chip" onClick={() => pick([...rows, ...snoozed])}>{t("shellui.threads.selectAll")}</button>
      <button type="button" className="crew-bp-chip" onClick={() => { pick([...open, ...archived].filter((row) => olderThan30Days(row, now))); setShowArchived(true); setShowSnoozed(true); }}>{t("shellui.threads.older")}</button>
      <button type="button" className="crew-bp-chip" onClick={() => { pick(archived); setShowArchived(true); }}>{t("shellui.threads.archived")}</button>
      <button type="button" className="crew-bp-chip" onClick={() => setPicked(new Set())}>{t("shellui.common.clear")}</button>
      <button type="button" className="crew-bp-chip" onClick={stop}>{t("shellui.common.done")}</button>
    </div> : <button type="button" className="crew-bp-toggle" onClick={() => setSelecting(true)}>{t("shellui.threads.select")}</button>}
    {selecting && <BulkBar bot={bot} chats={pickedRows.map((row) => row.chat)} cancel={stop} done={() => setPicked(new Set())} />}
    {rows.length ? list(rows, t("shellui.panel.tab.threads")) : <p className="crew-bp-empty">{searching ? t("shellui.threads.noMatch", { query: query.trim() }) : t("shellui.threads.none")}</p>}
    {snoozed.length > 0 && <>
      {!searching && <button type="button" className="crew-bp-toggle" aria-expanded={showSnoozed} onClick={() => setShowSnoozed((value) => !value)}>
        {showSnoozed ? t("shellui.threads.hideSnoozed") : t("shellui.threads.snoozedCount", { count: snoozed.length })}</button>}
      {(showSnoozed || searching) && list(snoozed, t("shellui.threads.snoozed"), true)}
    </>}
    {hidden.length > 0 && <>
      {/* While searching, archived matches show without the toggle. */}
      {!searching && <button type="button" className="crew-bp-toggle" aria-expanded={showArchived} onClick={() => setShowArchived((value) => !value)}>
        {showArchived ? t("shellui.threads.hideArchived") : t("shellui.threads.showArchived", { count: hidden.length })}</button>}
      {archivedShown && list(hidden, t("shellui.threads.archivedList"))}
    </>}
  </div>;
}
