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
import { Button, Select } from "../../../ui/index.js";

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
  // GP-06: show one bot's (or channel's) notices, and only unread ones.
  const [from, setFrom] = useState("all");
  const [status, setStatus] = useState<"all" | "unread">("all");
  const feedOn = useShellStatus().status?.settings.notifications.feed ?? true;
  const load = useCallback(() => { void shell.feed().then(setFeed, (error) => setProblem(problemOf(error))); }, []);
  useEffect(load, [load]);
  useCrewFeatureEvent(SHELL, "changed", load);
  const act = (action: () => Promise<unknown>) => void action().catch((error) => setProblem(problemOf(error)));
  const now = new Date();
  // Questions, approvals and failures are For you's (with their answers in place); listing them here too would say each twice.
  const listed = feed?.filter((entry) => entry.kind !== "needs-you" && entry.kind !== "failed" && matches(entry, query)) ?? [];
  const shown = listed.filter((entry) => (from === "all" || (entry.chat && `${entry.chat.kind}:${entry.chat.id}` === from)) && (status === "all" || !entry.read));
  // A feed turned off says so once; an empty feed shows nothing.
  if (!feedOn && !listed.length) return query ? null : <section className="crew-inbox-section" aria-label={t("inbox.title")}>
    <h3 className="crew-inbox-label">{t("inbox.title")}</h3><p className="crew-inbox-empty">{t("inbox.feedOff")}</p></section>;
  if (feed && !listed.length && !problem) return null;
  if (query && !shown.length) return null;
  const sources = [...new Map(listed.flatMap((entry) => entry.chat ? [[`${entry.chat.kind}:${entry.chat.id}`, entry.chat] as const] : [])).entries()].flatMap(([key, chat]) => {
    const name = chat.kind === "bot" ? view.roster.bots.find((bot) => bot.id === chat.id)?.name : view.roster.channels.find((channel) => channel.id === chat.id)?.name;
    return name ? [{ value: key, label: name }] : [];
  });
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
    {listed.length > 1 && <div className="crew-inbox-filters">
      {sources.length > 1 && <Select variant="chip" label={t("inbox.filterFrom")} value={from} onChange={setFrom} options={[{ value: "all", label: t("inbox.fromAll") }, ...sources]} />}
      <Select<"all" | "unread"> variant="chip" label={t("inbox.filterStatus")} value={status} onChange={setStatus} options={[{ value: "all", label: t("inbox.statusAll") }, { value: "unread", label: t("inbox.statusUnread") }]} />
    </div>}
    {!feedOn && <p className="crew-inbox-empty">{t("inbox.feedOff")}</p>}
    {problem && <p role="alert" className="crew-inbox-empty">{problem}</p>}
    {!shown.length && <p className="crew-inbox-empty">{t("inbox.noneMatch")}</p>}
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
