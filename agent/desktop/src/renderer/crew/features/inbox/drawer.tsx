import { useCallback, useEffect, useRef, useState } from "react";
import { Bell, X } from "lucide-react";
import type { CrewChat } from "../../../../shared.js";
import type { FeedEntry } from "../../../../main/crew-features/shell/index.js";
import { BotAvatar, ChannelAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { formatTime, problemOf, shell, SHELL, useShellStatus } from "../shell/api.js";
import { closeSettingsSheet, commandKey, drawerOpen } from "./store.js";

/** The header's bell: opens the notifications drawer, with the unread count beside it. */
export function BellButton() {
  const t = useT();
  const { status } = useShellStatus();
  const open = drawerOpen.use();
  const count = status?.feedUnread ?? 0;
  const label = count > 0 ? t("inbox.bellUnread", { count }) : t("inbox.title");
  return <button type="button" className="icon-button inbox-bell" aria-label={label} title={label} aria-haspopup="dialog" aria-expanded={open}
    onClick={() => drawerOpen.set(!open)}>
    <Bell size={16} aria-hidden="true" />
    {count > 0 && <span className="inbox-bell-count" aria-hidden="true">{count > 99 ? "99+" : count}</span>}
  </button>;
}

/** Opens and closes the drawer on Cmd/Ctrl+Shift+Y wherever focus is. */
export function DrawerShortcut() {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!commandKey(event) || !event.shiftKey || event.altKey || (event.code !== "KeyY" && event.key.toLowerCase() !== "y")) return;
      event.preventDefault();
      if (!drawerOpen.get()) closeSettingsSheet();
      drawerOpen.set(!drawerOpen.get());
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return null;
}

const sameDay = (at: number, now: Date) => new Date(at).toDateString() === now.toDateString();

/** The notifications drawer: the shell's feed, newest first, grouped Today and Earlier. */
export function NotificationsDrawer({ view }: { view: CrewView }) {
  const open = drawerOpen.use();
  return open ? <DrawerPanel view={view} close={() => drawerOpen.set(false)} /> : null;
}

function DrawerPanel({ view, close }: { view: CrewView; close: () => void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const [feed, setFeed] = useState<FeedEntry[] | null>(null);
  const [problem, setProblem] = useState("");
  const load = useCallback(() => { void shell.feed().then(setFeed, (error) => setProblem(problemOf(error))); }, []);
  useEffect(load, [load]);
  useCrewFeatureEvent(SHELL, "changed", load);
  useEffect(() => {
    const element = dialog.current;
    if (element && !element.open) element.showModal();
    // The native dialog traps focus while open and gives it back when it closes.
    return () => { if (element?.open) element.close(); };
  }, []);
  const act = (action: () => Promise<unknown>) => void action().catch((error) => setProblem(problemOf(error)));
  const now = new Date();
  const today = feed?.filter((entry) => sameDay(entry.at, now)) ?? [];
  const earlier = feed?.filter((entry) => !sameDay(entry.at, now)) ?? [];
  const first = feed?.[0]?.id;
  const row = (entry: FeedEntry) => <li key={entry.id}>
    <button type="button" className="inbox-row" autoFocus={entry.id === first} data-unread={entry.read ? undefined : ""} onClick={() => { act(() => shell.openNotice(entry.id)); close(); }}>
      <NoticeAvatar chat={entry.chat} view={view} />
      <span className="inbox-row-copy">
        <span className="inbox-row-head"><strong>{entry.title}</strong><time dateTime={new Date(entry.at).toISOString()}>{formatTime(entry.at)}</time></span>
        {entry.body && <span className="inbox-row-body">{entry.body}</span>}
      </span>
    </button>
  </li>;
  const group = (title: string, entries: FeedEntry[]) => entries.length > 0 && <section className="inbox-group" aria-label={title}>
    <h3>{title}</h3><ul>{entries.map(row)}</ul>
  </section>;
  return <dialog ref={dialog} className="inbox-drawer" aria-labelledby="inbox-drawer-title"
    onCancel={(event) => { event.preventDefault(); close(); }}
    onClick={(event) => { if (event.target === event.currentTarget) close(); }}>
    <div className="inbox-drawer-panel">
      <header>
        <h2 id="inbox-drawer-title">{t("inbox.title")}</h2>
        {feed && feed.some((entry) => !entry.read) && <button type="button" className="inbox-text-button" onClick={() => act(() => shell.markAllRead())}>{t("inbox.markAllRead")}</button>}
        {feed && feed.length > 0 && <button type="button" className="inbox-text-button" onClick={() => act(() => shell.clearFeed())}>{t("inbox.clear")}</button>}
        <button type="button" className="icon-button" aria-label={t("inbox.close")} title={t("inbox.close")} onClick={close}><X size={16} aria-hidden="true" /></button>
      </header>
      {problem && <p role="alert" className="inbox-problem">{problem}</p>}
      <div className="inbox-list">
        {feed && feed.length === 0 && <p className="inbox-empty">{t("inbox.empty")}</p>}
        {group(t("inbox.today"), today)}
        {group(t("inbox.earlier"), earlier)}
      </div>
    </div>
  </dialog>;
}

function NoticeAvatar({ chat, view }: { chat?: CrewChat; view: CrewView }) {
  const bot = chat?.kind === "bot" ? view.roster.bots.find((entry) => entry.id === chat.id) : undefined;
  if (bot) return <BotAvatar bot={bot} size={30} />;
  if (chat?.kind === "channel") return <ChannelAvatar size={30} />;
  return <span className="inbox-app-avatar" aria-hidden="true"><Bell size={14} /></span>;
}
