import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type DragEvent, type JSX, type ReactNode } from "react";
import { House, LayoutGrid, Search, X } from "lucide-react";
import type { CrewBot, CrewChannel, CrewChatKind, CrewMove } from "../../../shared.js";
import { BotAvatar, ChannelAvatar, avatarState } from "../Avatar.js";
import { ChatMenu, type MenuAction } from "../ChatMenu.js";
import { useModelName } from "../../components/ModelPicker.js";
import { sameChat, useCrewShell } from "../shell.js";
import { sidebarSections } from "../slots/sidebar.js";
import { mainViews } from "../slots/main-views.js";
import { useCrewView } from "../view.js";
import { dragging, endDrag, startDrag } from "./drag.js";
import { BotThreads } from "./BotThreads.js";
import { FolderDialog, type FolderDialogProps } from "./FolderDialog.js";
import { foldersOf } from "./folders.js";
import { botMenu, channelMenu, rename, type FolderDeps } from "./menus.js";
import { channelMembers, dropEdge, dropMove, listedBots, positionAfter, queuedChip, searchRoster, sectionMark, stepMove, threadsOf } from "./model.js";
import { NewMenu } from "./NewMenu.js";
import { PinnedTiles } from "./PinnedTiles.js";
import { ChatRow, type DropMark } from "./Rows.js";
import { Section } from "./Section.js";
import { MessageResults } from "../search/MessageResults.js";
import { searchable } from "../search/hits.js";
import { InboxRow } from "../inbox/InboxRow.js";
import { chatsInPlace, folderOf, PlaceGroups, useCrewPlace } from "../places/index.js";
import { ChiefBadge } from "../ChiefBadge.js";
import { useT } from "../locales/use-locale.js";
import { botGroups } from "../slots/workspace.js";
import { closeWorkspace, openWorkspace, useWorkspaceOpen, useWorkspacePageOpen } from "../workspace/index.js";
import { useDiscovery, useRosterUnlocks } from "../discovery/store.js";
import { workspaceRowShows } from "../discovery/gates.js";
import { useCall } from "../features/voice/call-store.js";

const EXPANDED_KEY = "crew.sidebar.expanded";
function loadExpanded(): Set<string> {
  try { return new Set(JSON.parse(localStorage.getItem(EXPANDED_KEY) ?? "[]") as string[]); } catch { return new Set(); }
}

export function CrewSidebar(): JSX.Element {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const modelName = useModelName();
  // A page (Board, Meeting notes, ...) open over the chat is the one current row; the chat's row steps back.
  const workspaceOpen = useWorkspaceOpen();
  // A Workspace page (Board, Files, ...) keeps the Workspace row selected: the sidebar is its way back.
  const workspacePage = useWorkspacePageOpen();
  const paged = workspaceOpen || mainViews.entries().some((entry) => entry.applies(view));
  // Exactly one current row: while the Inbox is open it is Inbox, and the chat beside it steps back.
  const selected = paged || shell.inboxOpen ? null : view.selected;
  // A row (or Home) leaves the Workspace page and the Inbox even when it is the chat already open under them.
  const go = (chat: Parameters<typeof view.select>[0]) => { closeWorkspace(); if (shell.inboxOpen) shell.toggleInbox(); view.select(chat); };
  // The open place's bots and channels (every place's when they show together).
  const place = useCrewPlace();
  const roster = useMemo(() => chatsInPlace(view.roster, place.places, place.shown), [view.roster, place.places, place.shown]);
  const chiefId = shell.crewSettings?.chiefId ?? null;
  const discovery = useDiscovery();
  // A second bot opens channels; the host re-reads the roster when its size changes.
  useRosterUnlocks(view.roster.bots.length, view.roster.channels.length);
  const [query, setQuery] = useState("");
  const [showHidden, setShowHidden] = useState(false);
  const [expanded, setExpanded] = useState(loadExpanded);
  const [menu, setMenu] = useState<{ label: string; at: { x: number; y: number }; actions: MenuAction[] } | null>(null);
  const [drop, setDrop] = useState<{ key: string; edge: "before" | "after" | "onto" } | null>(null);
  const [draggingBot, setDraggingBot] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const [folderDialog, setFolderDialog] = useState<Omit<FolderDialogProps, "close"> | null>(null);
  const [, tick] = useState(0);
  const opener = useRef<Element | null>(null);
  const searchField = useRef<HTMLInputElement>(null);
  const folders: FolderDeps = { editFolder: (bot, folder, file) => setFolderDialog({ bot, folder, file }) };
  const deps = { view, shell, folders };
  // The chat a call is open with shows a call mark on its row until the call ends.
  const call = useCall();
  const onCall = (chat: { kind: "bot" | "channel"; id: string }) => !!call && call.chat.kind === chat.kind && call.chat.id === chat.id;

  // Time labels age while nothing else changes.
  useEffect(() => { const timer = setInterval(() => tick((count) => count + 1), 60_000); return () => clearInterval(timer); }, []);
  useEffect(() => { try { localStorage.setItem(EXPANDED_KEY, JSON.stringify([...expanded])); } catch { /* the choice is kept for this session only */ } }, [expanded]);

  const result = useMemo(() => searchRoster(roster, view.state.conversations, query), [roster, view.state.conversations, query]);
  const { visible, hidden, archived } = listedBots(roster.bots);
  // Departments (and any other optional groups) show their bots under a group heading; the rest list plainly.
  const claimed = new Set(botGroups.entries().flatMap((group) => [...group.useClaimed(view)]));
  const shownBots = result ? [...visible, ...hidden].filter((bot) => result.bots.has(bot.id)) : [...visible, ...(showHidden ? hidden : [])];
  const shownChannels = result ? roster.channels.filter((channel) => result.channels.has(channel.id)) : roster.channels;
  const botIds = shownBots.map((bot) => bot.id), channelIds = shownChannels.map((channel) => channel.id);

  const closeMenu = useCallback(() => {
    setMenu(null);
    if (opener.current instanceof HTMLElement && opener.current.isConnected) opener.current.focus();
  }, []);
  // A row's actions are built when its menu opens, so they read current state (Advanced mode, flags) and idle rows build nothing.
  const openMenu = (label: string, actions: MenuAction[] | (() => MenuAction[])) => (at: { x: number; y: number }) => {
    opener.current = document.activeElement;
    setMenu({ label, at, actions: typeof actions === "function" ? actions() : actions });
  };

  /** `refocus`: a keyboard move keeps focus on the moved row; a drag leaves focus where the person put it. */
  function finishMove(move: CrewMove, ids: string[], name: string, before?: () => Promise<unknown>, refocus = true) {
    void shell.run(async () => { await before?.(); await window.desktop.crew.move(move); }).then(() => {
      setAnnouncement(t("shellui.sidebar.moved", { name, position: positionAfter(ids, move), total: ids.length }));
      // The row's node may be moved in the DOM, which drops focus; find it again.
      if (refocus) requestAnimationFrame(() => document.querySelector<HTMLElement>(`[data-crew-row="${move.kind}:${move.id}"]`)?.focus());
    });
  }

  function dragHandlers(kind: CrewChatKind, id: string, name: string, ids: string[]) {
    const key = `${kind}:${id}`;
    // The middle half of a bot row means "group with this bot" when a group offers it.
    const groupPlace = (box: DOMRect, y: number): "onto" | null => {
      const source = dragging();
      if (kind !== "bot" || source?.from !== "row" || y < box.top + box.height / 4 || y > box.bottom - box.height / 4) return null;
      return botGroups.entries().some((group) => group.botDrop?.onto(source.id, id)) ? "onto" : null;
    };
    const accepts = () => { const source = dragging(); return !result && !!source && source.kind === kind && !(source.from === "row" && source.id === id); };
    return {
      start: (event: DragEvent) => { if (result) return event.preventDefault(); startDrag(event, { kind, id, from: "row" }); setDraggingBot(kind === "bot"); },
      end: () => { endDrag(); setDraggingBot(false); setDrop(null); },
      over: (event: DragEvent) => {
        if (!accepts()) return;
        event.preventDefault(); event.stopPropagation();
        const box = event.currentTarget.getBoundingClientRect();
        const edge = groupPlace(box, event.clientY) ?? dropEdge(box.top, box.height, event.clientY);
        setDrop((current) => current?.key === key && current.edge === edge ? current : { key, edge });
      },
      leave: (event: DragEvent) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDrop((current) => current?.key === key ? null : current); },
      land: (event: DragEvent) => {
        const source = dragging();
        setDrop(null);
        if (!source || !accepts()) return;
        event.preventDefault(); event.stopPropagation();
        const box = event.currentTarget.getBoundingClientRect();
        const edge = dropEdge(box.top, box.height, event.clientY);
        const moved = roster.bots.find((bot) => bot.id === source.id)?.name ?? name;
        // A bot dropped on a bot: a group (departments) may take it (onto the middle: a new group; into another group: a move).
        if (kind === "bot" && source.from === "row" && botGroups.entries().some((group) => group.botDrop?.land(source.id, id, groupPlace(box, event.clientY) ?? edge, view))) return;
        if (source.from === "tile") {
          const unpin = () => window.desktop.crew.setFlags({ kind: "bot", id: source.id }, { pinned: false });
          if (source.id === id) void shell.run(unpin);
          else finishMove({ kind, id: source.id, target: id, edge }, ids.includes(source.id) ? ids : [...ids, source.id], moved, unpin, false);
          return;
        }
        const move = dropMove(kind, ids, source.id, id, edge);
        if (move) finishMove(move, ids, moved, undefined, false);
      },
    };
  }
  const markOf = (kind: CrewChatKind, id: string): DropMark => drop?.key === `${kind}:${id}` ? drop.edge : undefined;
  const renameDone = () => shell.setRenaming(null);
  const saveName = (target: Parameters<typeof rename>[0]) => (name: string) => { renameDone(); void shell.run(() => rename(target, name)); };
  const toggle = (id: string) => setExpanded((current) => { const next = new Set(current); if (next.has(id)) next.delete(id); else next.add(id); return next; });

  function botRow(bot: CrewBot, note?: string): ReactNode {
    const chat = { kind: "bot" as const, id: bot.id };
    const status = shell.status(chat);
    const threads = threadsOf(bot, view.state.conversations);
    const matched = result?.threads.get(bot.id);
    const onThread = selected?.kind === "bot" && selected.id === bot.id && !!selected.thread && selected.thread !== bot.conversationId;
    const nested = threads.length > 1 || foldersOf(bot).length > 0;
    const open = nested && (expanded.has(bot.id) || onThread || !!matched);
    const listed = matched ? threads.filter((entry) => entry.main || matched.has(entry.id)) : threads;
    return <Fragment key={bot.id}>
      <ChatRow rowKey={`bot:${bot.id}`} title={bot.name} fallback={[note, bot.role || modelName(bot.model)].filter(Boolean).join(" · ")} status={status}
        tooltip={t("chatActions.rowModel", { name: bot.name, model: modelName(bot.model) })}
        avatar={<span className="relative flex" title={t("roster.row.model", { model: modelName(bot.model) })}><BotAvatar bot={bot} size={24} state={status.paused ? undefined : avatarState(status)} />{bot.id === chiefId && <ChiefBadge size={12} />}</span>}
        selected={selected?.kind === "bot" && selected.id === bot.id && !open} dimmed={bot.hidden}
        renaming={shell.renaming === bot.id} rename={saveName({ kind: "bot", bot })} cancelRename={renameDone} startRename={() => shell.setRenaming(bot.id)}
        open={() => go(chat)} menu={openMenu(t("crew.sidebar.actions", { name: bot.name }), () => botMenu(bot, status, deps))}
        step={(delta) => { const move = stepMove("bot", botIds, bot.id, delta); if (move && !result) finishMove(move, botIds, bot.name); }}
        threads={nested ? { expanded: open, toggle: () => toggle(bot.id) } : undefined} pinned={bot.pinned} onCall={onCall(chat)}
        drop={markOf("bot", bot.id)} drag={dragHandlers("bot", bot.id, bot.name, botIds)} />
      {open && <BotThreads bot={bot} entries={listed} collapse={() => { if (expanded.has(bot.id)) toggle(bot.id); requestAnimationFrame(() => document.querySelector<HTMLElement>(`[data-crew-row="bot:${bot.id}"]`)?.focus()); }} searching={!!matched} view={view} shell={shell} folders={folders} openMenu={openMenu}
        saveName={(target) => saveName({ kind: "thread", chat: target })} cancelRename={renameDone} />}
    </Fragment>;
  }

  function channelRow(channel: CrewChannel): ReactNode {
    const chat = { kind: "channel" as const, id: channel.id };
    const status = shell.status(chat);
    // A channel named for its members (a bot-to-bot channel, "Nova, Orin") does not repeat them.
    const members = channelMembers(channel, roster.bots);
    return <ChatRow key={channel.id} rowKey={`channel:${channel.id}`} title={channel.name} fallback={members === channel.name ? "" : members} status={status}
      avatar={<ChannelAvatar size={24} state={avatarState(status)} />} selected={sameChat(selected, chat)}
      renaming={shell.renaming === channel.id} rename={saveName({ kind: "channel", channel })} cancelRename={renameDone} startRename={() => shell.setRenaming(channel.id)}
      open={() => go(chat)} menu={openMenu(t("crew.sidebar.actions", { name: channel.name }), () => channelMenu(channel, deps))} onCall={onCall(chat)}
      step={(delta) => { const move = stepMove("channel", channelIds, channel.id, delta); if (move && !result) finishMove(move, channelIds, channel.name); }}
      drop={markOf("channel", channel.id)} drag={dragHandlers("channel", channel.id, channel.name, channelIds)} />;
  }

  /** A Needs you row: opens the chat; it leaves the list once the person answers. */
  function attentionRow(chat: { kind: "bot" | "channel"; id: string }, title: string, avatar: ReactNode): ReactNode {
    const none = () => {};
    return <ChatRow key={`${chat.kind}:${chat.id}`} rowKey={`attention:${chat.kind}:${chat.id}`} title={title} fallback="" status={shell.status(chat)} avatar={avatar} label={t("roster.needsYou.open", { name: title })}
      selected={false} renaming={false} rename={none} cancelRename={none} startRename={none} open={() => go(chat)}
      menu={openMenu(t("crew.sidebar.actions", { name: title }), () => chat.kind === "bot" ? botMenu(roster.bots.find((bot) => bot.id === chat.id)!, shell.status(chat), deps) : channelMenu(roster.channels.find((channel) => channel.id === chat.id)!, deps))}
      step={none} drop={undefined} drag={{ start: (event) => event.preventDefault(), end: none, over: none, leave: none, land: none }} />;
  }

  // A pinned face dropped anywhere on the bot list (not on a row) unpins it.
  const listDrop = {
    onDragOver: (event: DragEvent) => { if (dragging()?.from === "tile") event.preventDefault(); },
    onDrop: (event: DragEvent) => {
      const source = dragging();
      if (source?.from !== "tile") return;
      event.preventDefault();
      void shell.run(() => window.desktop.crew.setFlags({ kind: "bot", id: source.id }, { pinned: false }));
    },
  };
  const nothing = !!result && !shownBots.length && !shownChannels.length;
  const botStatuses = shownBots.map((bot) => shell.status({ kind: "bot", id: bot.id }));
  const channelStatuses = shownChannels.map((channel) => shell.status({ kind: "channel", id: channel.id }));
  // Needs you: every bot and channel waiting on the person (an approval), in sidebar order, above the lists.
  const needsYou = result ? [] : [...shownBots.flatMap((bot, index) => botStatuses[index]!.awaitingApproval ? [{ kind: "bot" as const, bot }] : []),
    ...shownChannels.flatMap((channel, index) => channelStatuses[index]!.awaitingApproval ? [{ kind: "channel" as const, channel }] : [])];
  return <nav className="sidebar-navigation crew-sb" aria-label="Crew">
    <div className="crew-sb-top">
      <label className="crew-sb-search">
        <Search size={14} aria-hidden="true" />
        <input ref={searchField} type="search" aria-label={t("shellui.common.search")} placeholder={t("shellui.common.search")} value={query} onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Escape") { event.preventDefault(); if (query) setQuery(""); else searchField.current?.blur(); } }} />
        {query && <button type="button" className="crew-sb-clear" aria-label={t("shellui.sidebar.clearSearch")} onClick={() => { setQuery(""); searchField.current?.focus(); }}><X size={12} /></button>}
      </label>
      <NewMenu archived={archived.length} />
    </div>
    <div className="crew-sb-home">
      <button type="button" className="crew-sb-home-row" aria-current={!view.selected && !paged && !shell.inboxOpen && !workspaceOpen && !workspacePage ? "page" : undefined} onClick={() => go(null)}>
        <House size={15} aria-hidden="true" />{t("shellui.home.label")}</button>
      <InboxRow open={shell.inboxOpen} toggle={shell.toggleInbox} />
      {/* The Workspace row appears with the first page that has something to show (Cmd+K reaches it before). */}
      {(workspaceRowShows(discovery) || workspaceOpen || workspacePage) && <button type="button" className="crew-sb-home-row" aria-current={workspaceOpen || workspacePage ? "page" : undefined} onClick={openWorkspace}>
        <LayoutGrid size={15} aria-hidden="true" />{t("ui.workspace")}</button>}
    </div>
    <div className="crew-sb-list">
      {!result && <PinnedTiles bots={visible.filter((bot) => bot.pinned)} dropping={draggingBot} />}
      {nothing && !searchable(query) && <p className="crew-sb-empty">{t("shellui.sidebar.noMatch", { query: query.trim() })}</p>}
      {needsYou.length > 0 && <Section title={t("roster.needsYou")}>
        {needsYou.map((entry) => entry.kind === "bot" ? attentionRow({ kind: "bot", id: entry.bot.id }, entry.bot.name, <BotAvatar bot={entry.bot} size={24} state="approval" />)
          : attentionRow({ kind: "channel", id: entry.channel.id }, entry.channel.name, <ChannelAvatar size={24} state="approval" />))}
      </Section>}
      {(shownBots.length > 0 || (!result && hidden.length > 0)) && <Section title={t("crew.sidebar.bots")} collapse={result ? undefined : { id: "bots", mark: sectionMark(botStatuses), chip: queuedChip(botStatuses) }}>
        <div className="flex flex-col gap-0.5" {...listDrop}>
          {!result && botGroups.entries().map((group) => <Fragment key={group.id}>{group.render(view, (id, note) => {
            const bot = shownBots.find((entry) => entry.id === id);
            return bot ? botRow(bot, note) : null;
          })}</Fragment>)}
          <PlaceGroups bots={result ? shownBots : shownBots.filter((bot) => !claimed.has(bot.id))} render={(bots) => bots.map((bot) => botRow(bot))}
            onNewBot={(id) => { const target = place.places.places.find((entry) => entry.id === id); shell.newBot(target ? folderOf(target) : undefined); }} />
        </div>
        {!result && hidden.length > 0 && <button className="crew-hidden-toggle" aria-expanded={showHidden} onClick={() => setShowHidden(!showHidden)}>
          {showHidden ? t("crew.sidebar.hideHidden") : t("crew.sidebar.hiddenBots", { count: hidden.length })}</button>}
      </Section>}
      {shownChannels.length > 0 && <Section title={t("crew.sidebar.channels")} collapse={result ? undefined : { id: "channels", mark: sectionMark(channelStatuses), chip: queuedChip(channelStatuses) }}>
        {shownChannels.map(channelRow)}
      </Section>}
      {sidebarSections.entries().map((section) => <Fragment key={section.id}>{section.render(view)}</Fragment>)}
      <MessageResults query={query} onOpen={() => setQuery("")} />
    </div>
    <p className="sr-only" aria-live="polite">{announcement}</p>
    {folderDialog && <FolderDialog {...folderDialog} close={() => setFolderDialog(null)} />}
    {menu && <ChatMenu key={menu.label} label={menu.label} at={menu.at} actions={menu.actions} close={closeMenu} />}
  </nav>;
}
