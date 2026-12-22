import { useEffect, useRef, useState, type DragEvent, type KeyboardEvent, type MouseEvent } from "react";
import { rowsApi } from "../features/rows/store.js";
import { ChevronRight, MoreHorizontal, Plus } from "lucide-react";
import type { CrewBot, CrewChat, CrewThreadFolder } from "../../../shared.js";
import type { MenuAction } from "../ChatMenu.js";
import { sameChat, type CrewShell } from "../shell.js";
import type { CrewView } from "../slots/types.js";
import { FolderIcon } from "./FolderIcon.js";
import { folderMarks, groupThreads, isSnoozed, loadCollapsed, metaOf, nextWake, saveCollapsed } from "./folders.js";
import { threadChat, threadMenu, type FolderDeps } from "./menus.js";
import type { ThreadEntry } from "./model.js";
import { menuAt, ThreadRow } from "./Rows.js";
import { draggingFolder, draggingThread, endFolderDrag, endThreadDrag, folderMoveBy, startFolderDrag, startThreadDrag, threadDropAccepts } from "./thread-drag.js";
import { dropEdge } from "./model.js";
import { t, useT } from "../locales/use-locale.js";

export interface BotThreadsProps {
  /** Folds the bot's threads back under its row (Left in the list). */
  collapse(): void;
  bot: CrewBot;
  /** The bot's threads the sidebar lists (search may have narrowed them). */
  entries: ThreadEntry[];
  /** A search is narrowing the list: snoozed matches show and every folder is open. */
  searching: boolean;
  view: CrewView;
  shell: CrewShell;
  folders: FolderDeps;
  openMenu(label: string, actions: MenuAction[] | (() => MenuAction[])): (at: { x: number; y: number }) => void;
  saveName(chat: CrewChat): (name: string) => void;
  cancelRename(): void;
}

const marksSuffix = (marks: { waiting: boolean; working: boolean; unread: boolean }) =>
  `${marks.waiting ? t("shellui.row.labelWaiting") : ""}${marks.working ? t("crew.sidebar.labelWorking") : ""}${marks.unread ? t("crew.sidebar.labelNewReply") : ""}`;

/** Loose threads shown under a bot before Show all. */
export const THREAD_CAP = 6;

// One collapsed set for every bot, read once and shared by every list.
let collapsedStore: Set<string> | null = null;

/** A bot's threads under its row: loose threads first, then its folders; snoozed threads left out until they wake. */
export function BotThreads({ bot, entries, searching, view, shell, folders, openMenu, saveName, cancelRename, collapse }: BotThreadsProps) {
  const t = useT();
  const [collapsed, setCollapsed] = useState(() => (collapsedStore ??= loadCollapsed()));
  const [, wake] = useState(0);
  const [over, setOver] = useState<string | null>(null);
  const [dragged, setDragged] = useState<{ folder: string | null } | null>(null);
  const [folderDrop, setFolderDrop] = useState<{ id: string; edge: "before" | "after" } | null>(null);
  const [announcement, setAnnouncement] = useState("");
    const selected = view.selected;
  const now = Date.now();
  const isOpen = (entry: ThreadEntry) => sameChat(selected, threadChat(bot, entry));
  // Snoozed and done threads leave the list (the open one and search matches stay); pinned ones lead.
  const shown = entries.filter((entry) => entry.main || searching || isOpen(entry) || (!metaOf(bot, entry.id).done && !isSnoozed(metaOf(bot, entry.id).snooze, entry.updatedAt, now)));
  const grouped = groupThreads(bot, shown);
  const groups = grouped.folders;
  const pinnedFirst = (list: ThreadEntry[]) => [...list.filter((entry) => entry.main), ...list.filter((entry) => !entry.main && metaOf(bot, entry.id).pinned), ...list.filter((entry) => !entry.main && !metaOf(bot, entry.id).pinned)];
  const loose = pinnedFirst(grouped.loose);
  // Past six loose threads the rest wait behind Show all (the open one stays).
  const [showAll, setShowAll] = useState(false);
  const capped = !searching && !showAll && loose.length > THREAD_CAP;
  const listed = capped ? [...loose.slice(0, THREAD_CAP), ...loose.slice(THREAD_CAP).filter(isOpen)] : loose;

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

  /** A folder row's drag handlers: it moves among its bot's folders, with an accent line where it lands (N-152). */
  function folderDrag(folder: CrewThreadFolder) {
    const accepts = () => { const source = draggingFolder(); return !searching && !!source && source.botId === bot.id && source.folderId !== folder.id; };
    return {
      draggable: !searching,
      onDragStart: (event: DragEvent) => { if (searching) return event.preventDefault(); startFolderDrag(event, { botId: bot.id, folderId: folder.id }); },
      onDragEnd: () => { endFolderDrag(); setFolderDrop(null); },
      onDragOver: (event: DragEvent) => {
        if (!accepts()) return;
        event.preventDefault(); event.stopPropagation();
        const box = event.currentTarget.getBoundingClientRect();
        const edge = dropEdge(box.top, box.height, event.clientY);
        setFolderDrop((current) => current?.id === folder.id && current.edge === edge ? current : { id: folder.id, edge });
      },
      onDragLeave: (event: DragEvent) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setFolderDrop((current) => current?.id === folder.id ? null : current); },
      onDrop: (event: DragEvent) => {
        const source = draggingFolder();
        const edge = folderDrop?.id === folder.id ? folderDrop.edge : "before";
        setFolderDrop(null);
        if (!source || !accepts()) return;
        event.preventDefault(); event.stopPropagation();
        const by = folderMoveBy(bot.folders.map((entry) => entry.id), source.folderId, folder.id, edge);
        if (by) saveOrder(source.folderId, by);
      },
    };
  }

  function saveOrder(folderId: string, by: number) {
    void shell.run(() => window.desktop.crew.moveFolder(bot.id, folderId, by)).then(() => setAnnouncement(t("rosterCross.folderOrderSaved")));
  }

  function row(entry: ThreadEntry) {
    const target = threadChat(bot, entry);
    const folder = metaOf(bot, entry.id).folder ?? null;
    return <ThreadRow key={entry.id} id={entry.id} title={entry.title} main={entry.main} pinned={!entry.main && metaOf(bot, entry.id).pinned === true} status={shell.status(target)}
      selected={isOpen(entry) || (entry.main && sameChat(selected, { kind: "bot", id: bot.id, thread: bot.conversationId }))}
      renaming={shell.renaming === entry.id} rename={saveName({ kind: "bot", id: bot.id, thread: entry.id })} cancelRename={cancelRename}
      startRename={entry.main ? undefined : () => shell.setRenaming(entry.id)}
      open={() => view.select(target)} menu={openMenu(t("crew.sidebar.actions", { name: entry.main ? t("shellui.row.mainThread") : entry.title }), threadMenu(bot, entry, { view, shell, folders }))}
      drag={entry.main ? undefined : {
        start: (event) => { startThreadDrag(event, { botId: bot.id, conversationId: entry.id, folder }); setDragged({ folder }); },
        end: () => { endThreadDrag(); setDragged(null); setOver(null); },
      }} />;
  }

  function folderMenu(folder: CrewThreadFolder, threads: ThreadEntry[], index: number): MenuAction[] {
    const unread = threads.map((entry) => threadChat(bot, entry)).filter((chat) => shell.status(chat).unread);
    const move = (by: -1 | 1) => () => saveOrder(folder.id, by);
    return [
      { id: "settings", label: t("shellui.folders.settings"), run: () => folders.editFolder(bot, folder) },
      { id: "read", label: t("shellui.folders.markRead"), run: () => void shell.run(async () => {
        await rowsApi.read(unread.flatMap((chat) => chat.thread ? [chat.thread] : []));
        for (const chat of unread) await window.desktop.crew.markRead(chat);
      }) },
      ...(index > 0 ? [{ id: "up", label: t("shellui.folders.moveUp"), separated: true, run: move(-1) }] : []),
      ...(index < groups.length - 1 ? [{ id: "down", label: t("shellui.folders.moveDown"), separated: index === 0, run: move(1) }] : []),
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

  /** A folder row takes a dragged thread (into the folder) and a dragged folder (a new place). */
  function folderDropProps(folder: CrewThreadFolder) {
    const threads = dropTarget(folder.id), folders = folderDrag(folder);
    return {
      draggable: folders.draggable, onDragStart: folders.onDragStart, onDragEnd: folders.onDragEnd,
      onDragOver: (event: DragEvent) => { threads.onDragOver(event); folders.onDragOver(event); },
      onDragLeave: (event: DragEvent) => { threads.onDragLeave(event); folders.onDragLeave(event); },
      onDrop: (event: DragEvent) => { threads.onDrop(event); folders.onDrop(event); },
    };
  }

  /** Tree keys: Up/Down/Home/End move between the bot's rows, Left folds them back into the bot, F2 renames, Delete archives (with Undo). */
  function treeKeys(event: KeyboardEvent<HTMLDivElement>) {
    if (shell.renaming || event.altKey || event.metaKey || event.ctrlKey) return;
    const rows = [...event.currentTarget.querySelectorAll<HTMLElement>(".crew-sb-thread-button, .crew-sb-folder-button")];
    const at = rows.indexOf(document.activeElement as HTMLElement);
    if (at < 0) return;
    const focus = (index: number) => { event.preventDefault(); rows[Math.max(0, Math.min(rows.length - 1, index))]?.focus(); };
    const entry = shown.find((item) => (rows[at]!.dataset.thread ?? "") === item.id);
    switch (event.key) {
      case "ArrowDown": focus(at + 1); return;
      case "ArrowUp": focus(at - 1); return;
      case "Home": focus(0); return;
      case "End": focus(rows.length - 1); return;
      case "ArrowLeft": event.preventDefault(); collapse(); return;
      case "F2": if (entry && !entry.main) { event.preventDefault(); shell.setRenaming(entry.id); } return;
      case "Delete": case "Backspace": {
        if (!entry || entry.main) return;
        event.preventDefault();
        const chat: CrewChat = { kind: "bot", id: bot.id, thread: entry.id };
        void shell.run(async () => {
          await window.desktop.crew.archiveThread(chat, true);
          if (sameChat(view.selected, chat)) view.select({ kind: "bot", id: bot.id });
          shell.toast(t("shellui.menu.archivedBot", { name: entry.title }), () => shell.run(() => window.desktop.crew.archiveThread(chat, false)));
        }).then(() => rows[at + 1]?.isConnected ? rows[at + 1]!.focus() : rows[at - 1]?.focus());
        return;
      }
    }
  }

  return <div className="crew-sb-threads" role="group" aria-label={t("shellui.folders.threadsOf", { name: bot.name })} onKeyDown={treeKeys}>
    <p className="sr-only" aria-live="polite">{announcement}</p>
    {listed.map(row)}
    {capped && <button type="button" className="crew-sb-more" onClick={() => setShowAll(true)}>{t("roster.threads.showAll", { count: loose.length })}</button>}
    {showAll && loose.length > THREAD_CAP && !searching && <button type="button" className="crew-sb-more" onClick={() => setShowAll(false)}>{t("roster.threads.showFewer")}</button>}
    {/* With one thread besides Main, the next one is a row away. */}
    {!searching && loose.filter((entry) => !entry.main).length === 1 && !groups.length && <button type="button" className="crew-sb-more" onClick={() => void shell.newThread(bot.id)}>
      <Plus size={12} aria-hidden="true" />{t("shellui.threads.new")}</button>}
    {dragged?.folder && <div className="crew-sb-unfile" data-over={over === "" ? "" : undefined} {...dropTarget(null)}>{t("shellui.folders.removeFrom")}</div>}
    {groups.map(({ folder, threads }, index) => {
      const open = searching ? threads.length > 0 : !collapsed.has(key(folder));
      if (searching && !threads.length) return null;
      const marks = folderMarks(threads.map((entry) => shell.status(threadChat(bot, entry))));
      const menu = (event: MouseEvent | KeyboardEvent) => { event.preventDefault(); openMenu(t("crew.sidebar.actions", { name: folder.name }), folderMenu(folder, threads, index))(menuAt(event, event.currentTarget as HTMLElement)); };
      return <div key={folder.id} className="crew-sb-folder-group">
        <div className="crew-row-wrap crew-sb-folder relative" data-over={over === folder.id ? "" : undefined} data-drop={folderDrop?.id === folder.id ? folderDrop.edge : undefined}
          {...folderDropProps(folder)} onContextMenu={menu}>
          <button type="button" className="crew-sb-folder-button" aria-expanded={open} aria-label={`${t("shellui.folders.label", { name: folder.name, count: threads.length })}${open ? "" : marksSuffix(marks)}`}
            onClick={() => setFolderOpen(folder, !open)} onKeyDown={(event) => { if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) menu(event); }}>
            <FolderIcon icon={folder.icon} />
            <span className="crew-sb-thread-title">{folder.name}</span>
            {!open && marks.waiting && <span className="crew-sb-time" data-tone="approval">{t("shellui.inbox.status.waiting")}</span>}
            {!open && marks.working && <span className="crew-sb-working" aria-hidden="true" />}
            {!open && marks.unread && <span className="crew-unread" aria-hidden="true" />}
            <ChevronRight className="crew-sb-folder-chevron" size={12} aria-hidden="true" />
          </button>
          <span className="crew-sb-folder-actions">
            <button type="button" className="icon-button" aria-label={t("shellui.folders.newThreadIn", { name: folder.name })} onClick={() => newThreadIn(folder)}><Plus size={13} /></button>
            <button type="button" className="icon-button" aria-label={t("crew.sidebar.actions", { name: folder.name })} aria-haspopup="menu" onClick={menu}><MoreHorizontal size={13} /></button>
          </span>
        </div>
        {open && <div className="crew-sb-folder-threads">
          {threads.length ? threads.map(row) : <p className="crew-sb-folder-empty">{t("shellui.folders.empty")}</p>}
        </div>}
      </div>;
    })}
  </div>;
}
