import { useEffect, useRef, useState, type DragEvent, type KeyboardEvent, type MouseEvent } from "react";
import { ChevronRight, MoreHorizontal, Plus } from "lucide-react";
import type { CrewBot, CrewChat, CrewThreadFolder } from "../../../shared.js";
import type { MenuAction } from "../ChatMenu.js";
import { sameChat, type CrewShell } from "../shell.js";
import type { CrewView } from "../slots/types.js";
import { folderMarks, groupThreads, isSnoozed, loadCollapsed, metaOf, nextWake, saveCollapsed } from "./folders.js";
import { threadChat, threadMenu, type FolderDeps } from "./menus.js";
import type { ThreadEntry } from "./model.js";
import { menuAt, ThreadRow } from "./Rows.js";
import { draggingThread, endThreadDrag, startThreadDrag, threadDropAccepts } from "./thread-drag.js";

export interface BotThreadsProps {
  bot: CrewBot;
  /** The bot's threads the sidebar lists (search may have narrowed them). */
  entries: ThreadEntry[];
  /** A search is narrowing the list: snoozed matches show and every folder is open. */
  searching: boolean;
  view: CrewView;
  shell: CrewShell;
  folders: FolderDeps;
  openMenu(label: string, actions: MenuAction[]): (at: { x: number; y: number }) => void;
  saveName(chat: CrewChat): (name: string) => void;
  cancelRename(): void;
}

const marksSuffix = (marks: { waiting: boolean; working: boolean; unread: boolean }) =>
  `${marks.waiting ? ", waiting" : ""}${marks.working ? ", working" : ""}${marks.unread ? ", new reply" : ""}`;

// One collapsed set for every bot, read once and shared by every list.
let collapsedStore: Set<string> | null = null;

/** A bot's threads under its row: loose threads first, then its folders; snoozed threads left out until they wake. */
export function BotThreads({ bot, entries, searching, view, shell, folders, openMenu, saveName, cancelRename }: BotThreadsProps) {
  const [collapsed, setCollapsed] = useState(() => (collapsedStore ??= loadCollapsed()));
  const [, wake] = useState(0);
  const [over, setOver] = useState<string | null>(null);
  const [dragged, setDragged] = useState<{ folder: string | null } | null>(null);
    const selected = view.selected;
  const now = Date.now();
  const isOpen = (entry: ThreadEntry) => sameChat(selected, threadChat(bot, entry));
  const shown = entries.filter((entry) => entry.main || searching || isOpen(entry) || !isSnoozed(metaOf(bot, entry.id).snooze, entry.updatedAt, now));
  const { loose, folders: groups } = groupThreads(bot, shown);

  // Re-render when the next timed snooze ends.
  const soonest = nextWake(entries.map((entry) => metaOf(bot, entry.id)), now);
  useEffect(() => {
    if (soonest === null) return;
    const timer = setTimeout(() => wake((count) => count + 1), Math.min(soonest - Date.now() + 50, 2 ** 31 - 1));
    return () => clearTimeout(timer);
  }, [soonest]);

  const key = (folder: CrewThreadFolder) => `${bot.id}:${folder.id}`;
  const setFolderOpen = (folder: CrewThreadFolder, open: boolean) => setCollapsed((current) => {
    const next = new Set(current);
    if (open) next.delete(key(folder)); else next.add(key(folder));
    collapsedStore = next; saveCollapsed(next);
    return next;
  });
  // A folder opens when the person jumps to a thread inside it, not when the list remounts.
  const selectedThread = selected?.kind === "bot" && selected.id === bot.id ? selected.thread ?? null : null;
  const lastSelected = useRef(selectedThread);
  useEffect(() => {
    if (selectedThread === lastSelected.current) return;
    lastSelected.current = selectedThread;
    const home = groups.find((group) => group.threads.some((entry) => entry.id === selectedThread));
    if (home && collapsed.has(key(home.folder))) setFolderOpen(home.folder, true);
  });

  function dropTarget(folder: string | null) {
    const id = folder ?? "";
    return {
      onDragOver: (event: DragEvent) => {
        if (!threadDropAccepts(draggingThread(), bot.id, folder)) return;
        event.preventDefault(); event.stopPropagation();
        setOver(id);
      },
      onDragLeave: (event: DragEvent) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver((current) => current === id ? null : current); },
      onDrop: (event: DragEvent) => {
        const source = draggingThread();
        setOver(null);
        if (!source || !threadDropAccepts(source, bot.id, folder)) return;
        event.preventDefault(); event.stopPropagation();
        void shell.run(() => window.desktop.crew.setThreadMeta({ kind: "bot", id: bot.id, thread: source.conversationId }, { folder }));
      },
    };
  }

  function row(entry: ThreadEntry) {
    const target = threadChat(bot, entry);
    const folder = metaOf(bot, entry.id).folder ?? null;
    return <ThreadRow key={entry.id} title={entry.title} main={entry.main} status={shell.status(target)}
      selected={isOpen(entry) || (entry.main && sameChat(selected, { kind: "bot", id: bot.id, thread: bot.conversationId }))}
      renaming={shell.renaming === entry.id} rename={saveName({ kind: "bot", id: bot.id, thread: entry.id })} cancelRename={cancelRename}
      open={() => view.select(target)} menu={openMenu(`${entry.main ? "Main thread" : entry.title} actions`, threadMenu(bot, entry, { view, shell, folders }))}
      drag={entry.main ? undefined : {
        start: (event) => { startThreadDrag(event, { botId: bot.id, conversationId: entry.id, folder }); setDragged({ folder }); },
        end: () => { endThreadDrag(); setDragged(null); setOver(null); },
      }} />;
  }

  function folderMenu(folder: CrewThreadFolder, threads: ThreadEntry[], index: number): MenuAction[] {
    const unread = threads.map((entry) => threadChat(bot, entry)).filter((chat) => shell.status(chat).unread);
    const move = (by: -1 | 1) => () => void shell.run(() => window.desktop.crew.moveFolder(bot.id, folder.id, by));
    return [
      { id: "settings", label: "Folder settings", run: () => folders.editFolder(bot, folder) },
      { id: "read", label: "Mark folder as read", run: () => void shell.run(async () => { for (const chat of unread) await window.desktop.crew.markRead(chat); }) },
      ...(index > 0 ? [{ id: "up", label: "Move up", separated: true, run: move(-1) }] : []),
      ...(index < groups.length - 1 ? [{ id: "down", label: "Move down", separated: index === 0, run: move(1) }] : []),
    ];
  }

  function newThreadIn(folder: CrewThreadFolder) {
    void shell.run(async () => {
      const chat = await window.desktop.crew.newThread(bot.id);
      await window.desktop.crew.setThreadMeta(chat, { folder: folder.id });
      setFolderOpen(folder, true);
      view.select(chat);
    });
  }

  return <div className="crew-sb-threads" role="group" aria-label={`Threads of ${bot.name}`}>
    {loose.map(row)}
    {dragged?.folder && <div className="crew-sb-unfile" data-over={over === "" ? "" : undefined} {...dropTarget(null)}>Remove from folder</div>}
    {groups.map(({ folder, threads }, index) => {
      const open = searching ? threads.length > 0 : !collapsed.has(key(folder));
      if (searching && !threads.length) return null;
      const marks = folderMarks(threads.map((entry) => shell.status(threadChat(bot, entry))));
      const menu = (event: MouseEvent | KeyboardEvent) => { event.preventDefault(); openMenu(`${folder.name} actions`, folderMenu(folder, threads, index))(menuAt(event, event.currentTarget as HTMLElement)); };
      return <div key={folder.id} className="crew-sb-folder-group">
        <div className="crew-row-wrap crew-sb-folder relative" data-over={over === folder.id ? "" : undefined} {...dropTarget(folder.id)} onContextMenu={menu}>
          <button type="button" className="crew-sb-folder-button" aria-expanded={open} aria-label={`${folder.name}, ${threads.length} ${threads.length === 1 ? "thread" : "threads"}${open ? "" : marksSuffix(marks)}`}
            onClick={() => setFolderOpen(folder, !open)} onKeyDown={(event) => { if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) menu(event); }}>
            <span className="crew-sb-folder-icon" aria-hidden="true">{folder.icon}</span>
            <span className="crew-sb-thread-title">{folder.name}</span>
            {!open && marks.waiting && <span className="crew-sb-time" data-tone="approval">Waiting</span>}
            {!open && marks.working && <span className="crew-sb-working" aria-hidden="true" />}
            {!open && marks.unread && <span className="crew-unread" aria-hidden="true" />}
            <span className="crew-sb-time">{threads.length}</span>
            <ChevronRight className="crew-sb-folder-chevron" size={12} aria-hidden="true" />
          </button>
          <span className="crew-sb-folder-actions">
            <button type="button" className="icon-button" aria-label={`New thread in ${folder.name}`} onClick={() => newThreadIn(folder)}><Plus size={13} /></button>
            <button type="button" className="icon-button" aria-label={`${folder.name} actions`} aria-haspopup="menu" onClick={menu}><MoreHorizontal size={13} /></button>
          </span>
        </div>
        {open && <div className="crew-sb-folder-threads">
          {threads.length ? threads.map(row) : <p className="crew-sb-folder-empty">No threads yet</p>}
        </div>}
      </div>;
    })}
  </div>;
}
