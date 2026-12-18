import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Search, X } from "lucide-react";
import type { CrewChat } from "../../../shared.js";
import { openSettings } from "../../components/SettingsDialog.js";
import { BotAvatar, ChannelAvatar } from "../Avatar.js";
import { isMac, useCrewShell, type CrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import type { CrewView } from "../slots/types.js";
import { paletteCommands } from "../slots/palette.js";
import { flatten, moveHighlight, rankEntries, type PaletteEntry } from "./rank.js";
import { shortcutKeys, type CrewShortcutId } from "./shortcuts.js";
import { KeyCaps } from "./ShortcutSheet.js";
import { openHit, useMessageSearch, type SearchShell } from "../search/hits.js";
import { HitSnippet, useHitRows } from "../search/MessageResults.js";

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
      avatar: <BotAvatar bot={bot} size={22} />, run: open({ kind: "bot", id: bot.id }) });
  }
  for (const channel of roster.channels) {
    items.push({ id: `channel:${channel.id}`, group: "Channels", label: channel.name, pinned: channel.pinned,
      avatar: <ChannelAvatar size={22} />, run: open({ kind: "channel", id: channel.id }) });
  }
  for (const bot of bots) {
    for (const id of [bot.conversationId, ...bot.threads]) {
      const record = conversation(id);
      if (record?.archived) continue;
      const main = id === bot.conversationId;
      items.push({ id: `conversation:${id}`, group: "Conversations", queryOnly: true, label: record?.title || (main ? bot.name : "New thread"),
        detail: bot.name, keywords: [bot.name], recency: record?.updatedAt, avatar: <BotAvatar bot={bot} size={22} />,
        run: open(main ? { kind: "bot", id: bot.id } : { kind: "bot", id: bot.id, thread: id }) });
    }
  }
  for (const channel of roster.channels) {
    const record = conversation(channel.conversationId);
    items.push({ id: `conversation:${channel.conversationId}`, group: "Conversations", queryOnly: true, label: record?.title || channel.name,
      detail: channel.name, keywords: [channel.name], recency: record?.updatedAt, avatar: <ChannelAvatar size={22} />,
      run: open({ kind: "channel", id: channel.id }) });
  }
  const command = (id: string, label: string, run: () => void, shortcut?: CrewShortcutId, keywords: string[] = []) =>
    items.push({ id: `command:${id}`, group: "Commands", label, run, shortcut, keywords });
  const act = (action: () => Promise<unknown>) => () => void shell.run(action);
  const openBot = view.bot && !view.bot.archivedAt ? view.bot : undefined;
  command("new-bot", "New bot", shell.newBot, "new-bot", ["create"]);
  if (openBot) command("new-thread", `New thread with ${openBot.name}`, () => void shell.newThread(openBot.id).catch((error: Error) => view.report(error.message)), "new-thread");
  command("new-channel", "New channel", shell.newChannel, undefined, ["group", "create"]);
  command("gallery", "Ready-made bots", shell.openGallery, undefined, ["templates", "gallery"]);
  command("archived", "Archived bots", shell.openArchived, undefined, ["restore"]);
  if (openBot) {
    command("bot-settings", `Open settings for ${openBot.name}`, () => shell.openSettings(openBot.id), "bot-settings");
    command("rename", `Rename ${openBot.name}`, () => shell.setRenaming(openBot.id));
  }
  if (bots.some((bot) => !bot.paused)) command("pause-all", "Pause every bot", act(() => window.desktop.crew.pauseAll(true)), undefined, ["stop"]);
  if (bots.some((bot) => bot.paused)) command("resume-all", "Resume every bot", act(() => window.desktop.crew.pauseAll(false)), undefined, ["start"]);
  command("appearance", "Toggle light/dark", act(toggleAppearance), undefined, ["theme", "appearance", "dark mode"]);
  command("shortcuts", "Keyboard shortcuts", shell.openShortcuts, "shortcuts", ["help", "keys"]);
  command("settings", "Settings", () => openSettings("general", returnFocus), "settings", ["preferences", "account"]);
  for (const entry of paletteCommands.entries()) {
    if (!entry.hidden?.(view)) command(`feature-${entry.id}`, entry.label(view), () => entry.run(view), undefined, entry.keywords?.(view) ?? []);
  }
  return items;
}

/** The ⌘K / Ctrl+K switcher over bots, channels, conversations and commands. */
export function CommandPalette({ close }: { close(): void }) {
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
    avatar: avatar(22), snippet: <HitSnippet hit={hit} className="crew-search-snippet" />, run: () => openHit(hit, view, shell as SearchShell),
  }))], [base, hitRows, view, shell]);
  const sections = useMemo(() => rankEntries(items, query), [items, query]);
  const rows = useMemo(() => flatten(sections), [sections]);
  const current = rows[active];
  const optionId = (item: PaletteItem) => `${id}-${item.id}`;

  useEffect(() => {
    const element = dialog.current;
    if (element && !element.open) element.showModal();
  }, []);
  useEffect(() => { list.current?.querySelector<HTMLElement>("[aria-selected=true]")?.scrollIntoView?.({ block: "nearest" }); }, [active, rows]);

  /** Closes, puts focus back where it was, then runs the chosen action (which may move focus itself). */
  function finish(action?: () => void) {
    if (returnFocus?.isConnected) returnFocus.focus();
    close();
    action?.();
  }
  function onKeyDown(event: KeyboardEvent<HTMLDialogElement>) {
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); finish(); return; }
    if ((isMac ? event.metaKey : event.ctrlKey) && event.key.toLowerCase() === "k") { event.preventDefault(); event.stopPropagation(); finish(); return; }
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      setActive((index) => moveHighlight(index, rows.length, event.key === "ArrowDown" ? 1 : -1));
    } else if (event.key === "Enter" && !event.nativeEvent.isComposing) {
      event.preventDefault();
      if (current) finish(current.run);
    } else if (event.key === "Home" && rows.length) { event.preventDefault(); setActive(0); }
    else if (event.key === "End" && rows.length) { event.preventDefault(); setActive(rows.length - 1); }
  }

  return <dialog ref={dialog} className="crew-palette" aria-label="Command palette" onKeyDown={onKeyDown}
    onCancel={(event) => { event.preventDefault(); finish(); }}
    onMouseDown={(event) => { if (event.target === dialog.current) finish(); }}>
    <div className="crew-palette-search">
      <Search size={16} aria-hidden="true" />
      <input autoFocus role="combobox" aria-label="Search bots, conversations and commands" aria-expanded={rows.length > 0}
        aria-controls={`${id}-list`} aria-autocomplete="list" aria-activedescendant={current ? optionId(current) : undefined}
        placeholder="Search bots, channels, conversations" value={query} spellCheck={false}
        onChange={(event) => { setQuery(event.target.value); setActive(0); }} />
      <kbd aria-hidden="true">esc</kbd>
      <button type="button" className="icon-button" aria-label="Close" onClick={() => finish()}><X size={16} /></button>
    </div>
    <div ref={list} id={`${id}-list`} role="listbox" aria-label="Results" className="crew-palette-list"
      aria-activedescendant={current ? optionId(current) : undefined}>
      {sections.map((section) => <div key={section.group} role="group" aria-labelledby={`${id}-${section.group}`}>
        <div id={`${id}-${section.group}`} className="crew-palette-heading">{section.group}</div>
        {section.items.map((item) => {
          const index = rows.indexOf(item);
          const keys = item.shortcut ? shortcutKeys(item.shortcut, isMac) : [];
          return <div key={item.id} id={optionId(item)} role="option" aria-selected={index === active} className="crew-palette-option"
            onMouseMove={() => { if (index !== active) setActive(index); }}
            onMouseDown={(event) => event.preventDefault()} onClick={() => finish(item.run)}>
            {item.avatar}
            {item.snippet ? <span className="crew-search-hit-body">
              <span className="crew-palette-label">{item.label}</span>
              {item.snippet}
            </span> : <>
              <span className="crew-palette-label">{item.label}</span>
              {item.detail && <span className="crew-palette-detail">{item.detail}</span>}
            </>}
            {keys.length > 0 && <KeyCaps keys={keys.slice(0, 1)} />}
          </div>;
        })}
      </div>)}
    </div>
    {!rows.length && <p className="crew-palette-empty" role="status">{query.trim() ? `No results for “${query.trim()}”` : "Nothing here yet"}</p>}
  </dialog>;
}
