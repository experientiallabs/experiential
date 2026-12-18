import { useState, type KeyboardEvent } from "react";
import { MoreHorizontal, Plus } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { ChatMenu, type MenuAction } from "../ChatMenu.js";
import { sameChat, shortTime, useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { botThreads, filterThreads, type ThreadRow } from "./model.js";

function RenameField({ row, done }: { row: ThreadRow; done: () => void }) {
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
  return <input className="crew-bp-rename" aria-label={`Rename ${row.title}`} value={title} maxLength={80} autoFocus
    onFocus={(event) => event.currentTarget.select()} onChange={(event) => setTitle(event.target.value)} onKeyDown={keys} onBlur={save} />;
}

function Row({ bot, row }: { bot: CrewBot; row: ThreadRow }) {
  const shell = useCrewShell();
  const view = useCrewView();
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [renaming, setRenaming] = useState(false);
  const status = shell.status(row.chat);
  const crew = window.desktop.crew;
  const actions: MenuAction[] = [
    { id: "rename", label: "Rename", run: () => setRenaming(true) },
    { id: "main", label: "Set as main thread", run: () => void shell.run(() => crew.setMainThread(row.chat)) },
    { id: "archive", label: row.archived ? "Unarchive" : "Archive", run: () => void shell.run(() => crew.archiveThread(row.chat, !row.archived)) },
    { id: "delete", label: "Delete", danger: true, separated: true, run: () => void shell.run(async () => {
      if (await crew.deleteThread(row.chat) && sameChat(view.selected, row.chat)) view.select({ kind: "bot", id: bot.id });
    }) },
  ];
  const state = status.awaitingApproval ? "Needs approval" : status.working ? "Working" : status.waiting ? "Waiting" : shortTime(row.updatedAt || null);
  return <li className="crew-bp-thread">
    {renaming ? <RenameField row={row} done={() => setRenaming(false)} />
      : <button type="button" className="crew-bp-row" aria-current={sameChat(view.selected, row.chat) ? "page" : undefined} onClick={() => view.select(row.chat)}>
        <span className="crew-bp-row-title">{row.title}</span>
        {status.working && <span className="crew-bp-dot" aria-hidden="true" />}
        <span className="crew-bp-row-meta">{state}</span>
      </button>}
    {!row.main && !renaming && <button type="button" className="icon-button crew-bp-row-more" aria-label={`More for ${row.title}`} aria-haspopup="menu"
      onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu({ x: box.left - 150, y: box.bottom + 4 }); }}>
      <MoreHorizontal size={14} /></button>}
    {menu && <ChatMenu label={`${row.title} actions`} at={menu} actions={actions} close={() => setMenu(null)} />}
  </li>;
}

/** The bot's conversations: search, New thread, the main thread then threads newest first, archived ones folded. */
export function ThreadsTab({ bot }: { bot: CrewBot }) {
  const shell = useCrewShell();
  const view = useCrewView();
  const [query, setQuery] = useState("");
  const [showArchived, setShowArchived] = useState(false);
  const { open, archived } = botThreads(bot, view.state.conversations);
  const rows = filterThreads(open, query), hidden = filterThreads(archived, query);
  function keys(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === "Escape" && query) { event.preventDefault(); event.stopPropagation(); setQuery(""); }
  }
  return <div className="crew-bp-stack">
    <div className="crew-bp-toolbar">
      <input type="search" className="crew-bp-search" placeholder="Search threads" aria-label={`Search ${bot.name}'s threads`}
        value={query} onChange={(event) => setQuery(event.target.value)} onKeyDown={keys} />
      <button type="button" className="button" onClick={() => void shell.newThread(bot.id)}><Plus size={13} />New thread</button>
    </div>
    {rows.length ? <ul className="crew-bp-list" aria-label="Threads">{rows.map((row) => <Row key={row.conversationId} bot={bot} row={row} />)}</ul>
      : <p className="crew-bp-empty">Nothing matches “{query.trim()}”.</p>}
    {hidden.length > 0 && <>
      {/* While searching, archived matches show without the toggle. */}
      {!query.trim() && <button type="button" className="crew-bp-toggle" aria-expanded={showArchived} onClick={() => setShowArchived((value) => !value)}>
        {showArchived ? "Hide archived" : `Show archived (${hidden.length})`}</button>}
      {(showArchived || !!query.trim()) && <ul className="crew-bp-list" aria-label="Archived threads">{hidden.map((row) => <Row key={row.conversationId} bot={bot} row={row} />)}</ul>}
    </>}
  </div>;
}
