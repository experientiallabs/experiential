import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { ChevronRight, Search } from "lucide-react";
import { Kbd } from "../../ui/index.js";
import type { CrewChat } from "../../../shared.js";
import { openSettings } from "../../components/SettingsDialog.js";
import { BotAvatar, ChannelAvatar } from "../Avatar.js";
import { isMac, useCrewShell, type CrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import type { CrewView } from "../slots/types.js";
import { paletteCommands } from "../slots/palette.js";
import { flatten, foldChildren, moveHighlight, rankEntries, type PaletteEntry } from "./rank.js";
import { shortcutKeys, type CrewShortcutId } from "./shortcuts.js";
import { KeyCaps } from "./ShortcutSheet.js";
import { openHit, useMessageSearch, type SearchShell } from "../search/hits.js";
import { HitSnippet, useHitRows } from "../search/MessageResults.js";
import { t, useT } from "../locales/use-locale.js";
import { mainThreadTitle } from "../bot-panel/model.js";

interface PaletteItem extends PaletteEntry {
  detail?: string;
  avatar?: ReactNode;
  shortcut?: CrewShortcutId;
  /** A message hit's snippet, shown under the label. */
  snippet?: ReactNode;
  run(): void;
}

/** Flips light and dark; a "system" preference flips from what the system shows now. */
async function toggleAppearance() {
  const current = await window.desktop.appearance();
  const dark = current === "dark" || (current === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  await window.desktop.appearance(dark ? "light" : "dark");
}

function paletteItems(view: CrewView, shell: CrewShell, returnFocus: HTMLElement | null): PaletteItem[] {
  const { roster, state } = view;
  const conversation = (id: string) => state.conversations.find((entry) => entry.id === id);
  const bots = roster.bots.filter((bot) => !bot.archivedAt);
  const open = (chat: CrewChat) => () => view.select(chat);
  const items: PaletteItem[] = [];
  for (const bot of bots) {
    const ids = [bot.conversationId, ...bot.threads];
    items.push({ id: `bot:${bot.id}`, group: "Bots", label: bot.name, detail: bot.role, keywords: bot.role ? [bot.role] : [], pinned: bot.pinned,
      recency: Math.max(0, ...ids.map((id) => conversation(id)?.updatedAt ?? 0)),
      avatar: <BotAvatar bot={bot} size={24} />, run: open({ kind: "bot", id: bot.id }) });
  }
  for (const channel of roster.channels) {
    items.push({ id: `channel:${channel.id}`, group: "Channels", label: channel.name, pinned: channel.pinned,
      avatar: <ChannelAvatar size={24} />, run: open({ kind: "channel", id: channel.id }) });
  }
  for (const bot of bots) {
    for (const id of [bot.conversationId, ...bot.threads]) {
      const record = conversation(id);
      if (record?.archived) continue;
      const main = id === bot.conversationId;
      items.push({ id: `conversation:${id}`, group: "Conversations", queryOnly: true, label: main ? mainThreadTitle(bot, record) : record?.title || t("shellui.threads.new"),
        detail: bot.name, keywords: [bot.name, ...(main && record?.title ? [record.title] : [])], recency: record?.updatedAt, avatar: <BotAvatar bot={bot} size={24} />,
        run: open(main ? { kind: "bot", id: bot.id } : { kind: "bot", id: bot.id, thread: id }) });
    }
  }
  for (const channel of roster.channels) {
    const record = conversation(channel.conversationId);
    // The channel row above already opens this conversation; list it again only under its own title (P7).
    if (!record?.title || record.title === channel.name) continue;
    items.push({ id: `conversation:${channel.conversationId}`, group: "Conversations", queryOnly: true, label: record?.title || channel.name,
      detail: channel.name, keywords: [channel.name], recency: record?.updatedAt, avatar: <ChannelAvatar size={24} />,
      run: open({ kind: "channel", id: channel.id }) });
  }
  const command = (id: string, label: string, run: () => void, shortcut?: CrewShortcutId, keywords: string[] = [], parent?: string) =>
    items.push({ id: `command:${id}`, group: "Commands", label, run, shortcut, keywords, ...parent ? { parent } : {} });
  const act = (action: () => Promise<unknown>) => () => void shell.run(action);
  const openBot = view.bot && !view.bot.archivedAt ? view.bot : undefined;
  command("new-bot", t("crew.sidebar.newBot"), shell.newBot, "new-bot", ["create"]);
  if (openBot) command("new-thread", t("shellui.new.threadWith", { name: openBot.name }), () => void shell.newThread(openBot.id).catch((error: Error) => view.report(error.message)), "new-thread");
  command("new-channel", t("crew.sidebar.newChannel"), shell.newChannel, undefined, ["group", "create"]);
  command("gallery", t("sharing.menu.readyMadeBots"), shell.openGallery, undefined, ["bots", "gallery", t("shellui.gallery.title")]);
  // Commands with nothing to act on stay out: Archived bots once a bot is archived, Pause every bot once there are two.
  if (roster.bots.some((bot) => bot.archivedAt)) command("archived", t("shellui.archived.title"), shell.openArchived, undefined, ["restore"]);
  if (openBot) {
    command("bot-settings", t("shellui.palette.botSettings", { name: openBot.name }), () => shell.openSettings(openBot.id), "bot-settings");
    command("rename", t("shellui.threads.renameNamed", { name: openBot.name }), () => shell.setRenaming(openBot.id));
  }
  // Stop all work while any bot works: turns and rounds stop, nobody is paused.
  if (view.state.active.length) command("stop-all", t("roster.stopAll"), act(() => window.desktop.crew.stopAll()), undefined, ["stop", "halt", "cancel"]);
  if (bots.length > 1 && bots.some((bot) => !bot.paused)) command("pause-all", t("pause.menuPauseAll"), act(() => window.desktop.crew.pauseAll(true)), undefined, ["stop"]);
  if (bots.some((bot) => bot.paused)) command("resume-all", t("tray.resumeAll"), act(() => window.desktop.crew.pauseAll(false)), undefined, ["start"]);
  command("appearance", t("shellui.palette.toggleTheme"), act(toggleAppearance), undefined, ["theme", "appearance", "dark mode"]);
  command("shortcuts", t("shellui.palette.shortcuts"), shell.openShortcuts, "shortcuts", ["help", "keys"]);
  command("settings", t("shellui.panel.settings"), () => openSettings("general", returnFocus), "settings", ["preferences", "account"]);
  for (const entry of paletteCommands.entries()) {
    // A bot's settings sections fold under its "Open settings" row (foldChildren).
    const part = openBot && entry.id.startsWith("settings-page-") ? "command:bot-settings" : undefined;
    if (!entry.hidden?.(view)) command(`feature-${entry.id}`, entry.label(view), () => entry.run(view), undefined, entry.keywords?.(view) ?? [], part);
  }
  return items;
}

/** The ⌘K / Ctrl+K switcher over bots, channels, conversations and commands. */
export function CommandPalette({ close }: { close(): void }) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const dialog = useRef<HTMLDialogElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const [returnFocus] = useState(() => document.activeElement instanceof HTMLElement ? document.activeElement : null);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const id = useId();
  const messages = useMessageSearch(query, { delay: 150, limit: 12 });
  const hitRows = useHitRows(messages.result?.hits);
  const base = useMemo(() => paletteItems(view, shell, returnFocus), [view, shell, returnFocus]);
  const items = useMemo(() => [...base, ...hitRows.map(({ hit, label, avatar }, index): PaletteItem => ({
    id: `message:${index}:${hit.conversationId}:${hit.runId}:${hit.at}`, group: "Messages", label, matched: true, queryOnly: true,
    avatar: avatar(24), snippet: <HitSnippet hit={hit} className="crew-search-snippet" />, run: () => openHit(hit, view, shell as SearchShell),
  }))], [base, hitRows, view, shell]);
  // Parent rows the person opened (Enter, a click or the end arrow on a folded row).
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set());
  const { sections, folded } = useMemo(() => foldChildren(rankEntries(items, query), items, expanded), [items, query, expanded]);
  const rows = useMemo(() => flatten(sections), [sections]);
  const current = rows[active];
  const optionId = (item: PaletteItem) => `${id}-${item.id}`;

  useEffect(() => {
    const element = dialog.current;
    if (element && !element.open) element.showModal();
    // showModal focuses the first focusable element; the search field is where typing goes.
    element?.querySelector<HTMLInputElement>("input")?.focus();
  }, []);
  useEffect(() => { list.current?.querySelector<HTMLElement>("[aria-selected=true]")?.scrollIntoView?.({ block: "nearest" }); }, [active, rows]);

  /** Closes, puts focus back where it was, then runs the chosen action (which may move focus itself). */
  function finish(action?: () => void) {
    if (returnFocus?.isConnected) returnFocus.focus();
    close();
    action?.();
  }
  /** A folded parent opens its parts in place; any other row runs. */
  function choose(item: PaletteItem) {
    if (folded.has(item.id)) setExpanded((current) => new Set([...current, item.id]));
    else finish(item.run);
  }
  function onKeyDown(event: KeyboardEvent<HTMLDialogElement>) {
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); finish(); return; }
    if ((isMac ? event.metaKey : event.ctrlKey) && event.key.toLowerCase() === "k") { event.preventDefault(); event.stopPropagation(); finish(); return; }
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      setActive((index) => moveHighlight(index, rows.length, event.key === "ArrowDown" ? 1 : -1));
    } else if (event.key === "Enter" && !event.nativeEvent.isComposing) {
      event.preventDefault();
      if (current) choose(current);
    } else if (event.key === "Home" && rows.length) { event.preventDefault(); setActive(0); }
    else if (event.key === "End" && rows.length) { event.preventDefault(); setActive(rows.length - 1); }
    else if ((event.key === "ArrowRight" || event.key === "ArrowLeft") && current && folded.has(current.id) && (event.target as HTMLInputElement).selectionStart === query.length) {
      event.preventDefault(); choose(current);
    }
  }

  return <dialog ref={dialog} className="crew-palette" aria-label={t("shellui.palette.label")} onKeyDown={onKeyDown}
    onCancel={(event) => { event.preventDefault(); finish(); }}
    onMouseDown={(event) => { if (event.target === dialog.current) finish(); }}>
    <div className="crew-palette-search">
      <Search size={16} aria-hidden="true" />
      <input autoFocus role="combobox" aria-label={t("shellui.palette.searchLabel")} aria-expanded={rows.length > 0}
        aria-controls={`${id}-list`} aria-autocomplete="list" aria-activedescendant={current ? optionId(current) : undefined}
        placeholder={t("shellui.palette.placeholder")} value={query} spellCheck={false}
        onChange={(event) => { setQuery(event.target.value); setActive(0); }} />
      <button type="button" className="crew-palette-esc" aria-label={t("crew.editor.close")} onClick={() => finish()}><Kbd>{t("shellui.palette.esc")}</Kbd></button>
    </div>
    <div ref={list} id={`${id}-list`} role="listbox" aria-label={t("shellui.palette.results")} className="crew-palette-list"
      aria-activedescendant={current ? optionId(current) : undefined}>
      {sections.map((section) => <div key={section.group} role="group" aria-labelledby={`${id}-${section.group}`}>
        <div id={`${id}-${section.group}`} className="crew-palette-heading">{t(`shellui.palette.group.${section.group.toLowerCase()}`)}</div>
        {section.items.map((item) => {
          const index = rows.indexOf(item);
          const keys = item.shortcut ? shortcutKeys(item.shortcut, isMac) : [];
          return <div key={item.id} id={optionId(item)} role="option" aria-selected={index === active} className="crew-palette-option"
            onMouseMove={() => { if (index !== active) setActive(index); }}
            data-part={item.parent && expanded.has(item.parent) ? "" : undefined}
            onMouseDown={(event) => event.preventDefault()} onClick={() => choose(item)}>
            {item.avatar}
            {item.snippet ? <span className="crew-search-hit-body">
              <span className="crew-palette-label">{item.label}</span>
              {item.snippet}
            </span> : <>
              <span className="crew-palette-label">{item.label}</span>
              {item.detail && item.detail !== item.label && <span className="crew-palette-detail">{item.detail}</span>}
            </>}
            {keys.length > 0 && !folded.has(item.id) && <KeyCaps keys={keys.slice(0, 1)} />}
            {folded.has(item.id) && <ChevronRight size={14} aria-hidden="true" className="crew-palette-more" />}
          </div>;
        })}
      </div>)}
    </div>
    {/* Message search runs beside the list: say while it looks, and when it did not work, with one Try again. */}
    {messages.loading && query.trim().length > 1 && <p className="crew-palette-empty" role="status">{t("nav.searching")}</p>}
    {messages.failed && !messages.loading && <p className="crew-palette-empty" role="alert">{t("nav.searchFailed")}{" "}
      <button type="button" className="crew-search-retry" onMouseDown={(event) => event.preventDefault()} onClick={messages.retry}>{t("shellui.search.retry")}</button></p>}
    {!rows.length && !messages.loading && !messages.failed && <p className="crew-palette-empty" role="status">{query.trim() ? t("shellui.palette.noResults", { query: query.trim() }) : t("shellui.palette.empty")}</p>}
  </dialog>;
}
