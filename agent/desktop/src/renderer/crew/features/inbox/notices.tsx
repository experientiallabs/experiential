import { useCallback, useEffect, useState } from "react";
import { Bell } from "lucide-react";
import type { CrewChat } from "../../../../shared.js";
import type { FeedEntry } from "../../../../main/crew-features/shell/index.js";
import { BotAvatar, ChannelAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { formatTime, problemOf, shell, SHELL, useShellStatus } from "../shell/api.js";
import { plainSnippet } from "../../search/hits.js";
import { Button } from "../../../ui/index.js";

const sameDay = (at: number, now: Date) => new Date(at).toDateString() === now.toDateString();
const matches = (entry: FeedEntry, query: string) => query.toLowerCase().split(/\s+/).filter(Boolean)
  .every((word) => `${entry.title}\n${entry.body}`.toLowerCase().includes(word));

/** Unread notifications, for the Inbox row and Mark all as read. */
export function useUnreadNotices(): number {
  return useShellStatus().status?.feedUnread ?? 0;
}

/**
 * The Inbox's Notifications: the shell's feed (replies in other chats, problems, spend caps and
 * what features report), newest first, Today and Earlier. A row opens its chat.
 */
export function Notices({ view, query, close }: { view: CrewView; query: string; close(): void }) {
  const t = useT();
  const [feed, setFeed] = useState<FeedEntry[] | null>(null);
  const [problem, setProblem] = useState("");
  const load = useCallback(() => { void shell.feed().then(setFeed, (error) => setProblem(problemOf(error))); }, []);
  useEffect(load, [load]);
  useCrewFeatureEvent(SHELL, "changed", load);
  const act = (action: () => Promise<unknown>) => void action().catch((error) => setProblem(problemOf(error)));
  const now = new Date();
  // Questions, approvals and failures are For you's (with their answers in place); listing them here too would say each twice.
  const shown = feed?.filter((entry) => entry.kind !== "needs-you" && entry.kind !== "failed" && matches(entry, query)) ?? [];
  if (feed && !shown.length && !problem) return null;
  if (query && !shown.length) return null;
  const row = (entry: FeedEntry) => <li key={entry.id} className="crew-inbox-item" data-unread={entry.read ? undefined : ""}>
    <button type="button" className="crew-inbox-open" onClick={() => { act(() => shell.openNotice(entry.id)); close(); }}>
      <NoticeAvatar chat={entry.chat} view={view} />
      <span className="crew-inbox-copy">
        <span className="crew-inbox-meta">{!entry.read && <i className="crew-inbox-dot" aria-hidden="true" />}<span className="crew-inbox-name">{entry.title}</span><time className="crew-inbox-time" dateTime={new Date(entry.at).toISOString()}>{formatTime(entry.at)}</time></span>
        {entry.body && <span className="crew-inbox-headline">{plainSnippet(entry.body)}</span>}
      </span>
    </button>
  </li>;
  const group = (title: string, entries: FeedEntry[]) => entries.length > 0 && <section className="crew-inbox-notices-day" aria-label={title}>
    <h4 className="crew-inbox-day">{title}</h4><ul className="crew-inbox-list">{entries.map(row)}</ul>
  </section>;
  return <section className="crew-inbox-section" aria-label={t("inbox.title")}>
    <h3 className="crew-inbox-label">{t("inbox.title")}
      {feed && feed.length > 0 && <Button variant="ghost" size="sm" className="ms-auto" onClick={() => act(() => shell.clearFeed())}>{t("inbox.clear")}</Button>}
    </h3>
    {problem && <p role="alert" className="crew-inbox-empty">{problem}</p>}
    {group(t("inbox.today"), shown.filter((entry) => sameDay(entry.at, now)))}
    {group(t("inbox.earlier"), shown.filter((entry) => !sameDay(entry.at, now)))}
  </section>;
}

function NoticeAvatar({ chat, view }: { chat?: CrewChat; view: CrewView }) {
  const bot = chat?.kind === "bot" ? view.roster.bots.find((entry) => entry.id === chat.id) : undefined;
  if (bot) return <BotAvatar bot={bot} size={32} />;
  if (chat?.kind === "channel") return <ChannelAvatar size={32} />;
  return <span className="inbox-app-avatar" aria-hidden="true"><Bell size={14} /></span>;
}
