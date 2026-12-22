import { useMemo, useState, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";
import type { CrewChat, CrewInboxItem } from "../../../shared.js";
import { BotAvatar, ChannelAvatar } from "../Avatar.js";
import { shortTime, useCrewShell, type CrewChatStatus } from "../shell.js";
import { useCrewView } from "../view.js";
import { conversationRows, type ConversationRow, type ConversationStatus } from "./model.js";
import { InboxItemRow } from "./parts.js";
import type { InboxFilter } from "./filters.js";
import { t, useT } from "../locales/use-locale.js";

export function statusWord(status: CrewChatStatus): ConversationStatus {
  if (status.working) return "working";
  if (status.waiting > 0 || status.queued || status.awaitingApproval) return "waiting";
  return status.unread ? "unread" : "read";
}
const statusLabel = (status: ConversationStatus) => t(`shellui.inbox.status.${status}`);

/** The window's conversations with their live status, newest first. */
export function useConversationRows(): ConversationRow[] {
  const view = useCrewView();
  const shell = useCrewShell();
  return useMemo(() => conversationRows(view.roster, view.state.conversations, (chat: CrewChat) => statusWord(shell.status(chat))),
    [view.roster, view.state.conversations, shell]);
}

/** A conversation's face: its bot's, or the channel mark. */
export function RowAvatar({ row }: { row: ConversationRow }) {
  const view = useCrewView();
  const bot = row.chat.kind === "bot" ? view.roster.bots.find((entry) => entry.id === row.chat.id) : undefined;
  return bot ? <BotAvatar bot={bot} size={24} /> : <ChannelAvatar size={24} />;
}

export function ConversationLine({ row }: { row: ConversationRow }) {
  const view = useCrewView();
  const subtitle = row.title === row.ownerName ? null : row.ownerName;
  return <li className="crew-inbox-convo">
    <button type="button" className="crew-inbox-convo-open" onClick={() => view.select(row.chat)}>
      <RowAvatar row={row} />
      <span className="crew-inbox-convo-title">{row.title}{subtitle && <span> · {subtitle}</span>}</span>
      {row.status !== "read" && <span className="crew-inbox-convo-status" data-status={row.status}>{statusLabel(row.status)}</span>}
      <span className="crew-inbox-time">{shortTime(row.updatedAt)}</span>
    </button>
  </li>;
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return <section className="crew-inbox-section" aria-label={title}>
    <h3 className="crew-inbox-label">{title}</h3>
    {children}
  </section>;
}

/**
 * Below the inbox: the conversations at work or waiting right now, and done items behind a toggle.
 * Finished conversations that need nothing are Home's Recent list, never repeated here.
 */
export function InboxThreads({ done, openItem, filter }: { done: CrewInboxItem[]; openItem: (id: string) => void; filter?: InboxFilter }) {
  const t = useT();
  // The filter bar narrows these too: one bot or channel, and working or waiting.
  const rows = useConversationRows().filter((row) => (!filter?.who || row.owner === filter.who) && (!filter?.status || filter.status === "needs" ? true : row.status === filter.status));
  const [showDone, setShowDone] = useState(false);
  const view = useCrewView();
  const active = rows.filter((row) => row.status === "working" || row.status === "waiting");
  // Threads the person pinned stay at hand here, whatever they are doing.
  const pinned = rows.filter((row) => row.chat.kind === "bot" && !!row.chat.thread
    && !!view.roster.bots.find((bot) => bot.id === row.chat.id)?.threadMeta[row.chat.thread]?.pinned);
  return <>
    {pinned.length > 0 && <Section title={t("roster.inbox.pinnedThreads")}>
      <ul>{pinned.map((row) => <ConversationLine key={row.conversationId} row={row} />)}</ul>
    </Section>}
    {active.length > 0 && <Section title={t("shellui.inbox.active")}>
      <ul>{active.map((row) => <ConversationLine key={row.conversationId} row={row} />)}</ul>
    </Section>}
    {done.length > 0 && <div className="crew-inbox-section">
      <button type="button" className="crew-inbox-label crew-inbox-toggle" aria-expanded={showDone} onClick={() => setShowDone(!showDone)}>
        <ChevronRight size={13} data-open={showDone ? "" : undefined} />{t("shellui.common.done")}
      </button>
      {showDone && <ul className="crew-inbox-list">{done.slice(0, 50).map((item) => <InboxItemRow key={item.id} item={item} open={() => openItem(item.id)} reply={() => openItem(item.id)} />)}</ul>}
    </div>}
  </>;
}
