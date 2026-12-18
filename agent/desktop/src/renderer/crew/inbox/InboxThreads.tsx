import { useMemo, useState, type ReactNode } from "react";
import { ChevronRight, PinOff } from "lucide-react";
import type { CrewChat, CrewInboxItem } from "../../../shared.js";
import { BotAvatar, ChannelAvatar } from "../Avatar.js";
import { shortTime, useCrewShell, type CrewChatStatus } from "../shell.js";
import { useCrewView } from "../view.js";
import { FINISHED_LIMIT, conversationRows, filterRows, type ConversationRow, type ConversationStatus, type StatusFilter } from "./model.js";
import { InboxItemRow } from "./parts.js";
import { Select } from "../../ui/index.js";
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

function RowAvatar({ row }: { row: ConversationRow }) {
  const view = useCrewView();
  const bot = row.chat.kind === "bot" ? view.roster.bots.find((entry) => entry.id === row.chat.id) : undefined;
  return bot ? <BotAvatar bot={bot} size={24} /> : <ChannelAvatar size={24} />;
}

export function ConversationLine({ row, unpin }: { row: ConversationRow; unpin?: () => void }) {
  const t = useT();
  const view = useCrewView();
  const subtitle = row.title === row.ownerName ? null : row.ownerName;
  return <li className="crew-inbox-convo">
    <button type="button" className="crew-inbox-convo-open" onClick={() => view.select(row.chat)}>
      <RowAvatar row={row} />
      <span className="crew-inbox-convo-title">{row.title}{subtitle && <span> · {subtitle}</span>}</span>
      {row.status !== "read" && <span className="crew-inbox-convo-status" data-status={row.status}>{statusLabel(row.status)}</span>}
      <span className="crew-inbox-time">{shortTime(row.updatedAt)}</span>
    </button>
    {unpin && <button type="button" className="icon-button crew-inbox-convo-unpin" aria-label={t("shellui.inbox.unpinNamed", { name: row.ownerName })} onClick={unpin}><PinOff size={13} /></button>}
  </li>;
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return <section className="crew-inbox-section" aria-label={title}>
    <h3 className="crew-inbox-label">{title}</h3>
    {children}
  </section>;
}

/** Below the inbox: pinned, active and finished conversations, the filters, and done items (N-260..N-264). */
export function InboxThreads({ done, openItem }: { done: CrewInboxItem[]; openItem: (id: string) => void }) {
  const t = useT();
  const shell = useCrewShell();
  const rows = useConversationRows();
  const [owner, setOwner] = useState("all");
  const [status, setStatus] = useState<StatusFilter>("any");
  const [showDone, setShowDone] = useState(false);
  const filtering = owner !== "all" || status !== "any";
  const owners = useMemo(() => [...new Map(rows.map((row) => [row.owner, row.ownerName])).entries()], [rows]);
  const pinned = rows.filter((row) => row.pinned).slice(0, FINISHED_LIMIT);
  const shown = filterRows(rows, owner, status);
  const active = shown.filter((row) => row.status !== "read");
  const finished = shown.filter((row) => row.status === "read").slice(0, FINISHED_LIMIT);
  const unpin = (row: ConversationRow) => () => void shell.run(() => window.desktop.crew.setFlags({ kind: row.chat.kind, id: row.chat.id }, { pinned: false }));
  return <>
    {pinned.length > 0 && !filtering && <Section title={t("shellui.inbox.pinned")}>
      <ul>{pinned.map((row) => <ConversationLine key={row.conversationId} row={row} unpin={unpin(row)} />)}</ul>
    </Section>}
    <div className="crew-inbox-filters">
      <Select variant="chip" label={t("shellui.inbox.botOrChannel")} value={owner} onChange={setOwner}
        options={[{ value: "all", label: t("shellui.inbox.allOwners") }, ...owners.map(([key, name]) => ({ value: key, label: name }))]} />
      <Select<StatusFilter> variant="chip" label={t("shellui.inbox.statusFilter")} value={status} onChange={setStatus}
        options={[{ value: "any", label: t("shellui.inbox.anyStatus") }, { value: "working", label: statusLabel("working") }, { value: "waiting", label: statusLabel("waiting") }, { value: "read", label: statusLabel("read") }]} />
    </div>
    {filtering && !active.length && !finished.length && <p className="crew-inbox-empty">
      {t("shellui.inbox.noFilterMatch")} <button type="button" className="crew-inbox-link" onClick={() => { setOwner("all"); setStatus("any"); }}>{t("shellui.inbox.clearFilters")}</button>
    </p>}
    {active.length > 0 && <Section title={t("shellui.inbox.active")}>
      <ul>{active.map((row) => <ConversationLine key={row.conversationId} row={row} />)}</ul>
    </Section>}
    {finished.length > 0 && <Section title={t("shellui.inbox.finished")}>
      <ul>{finished.map((row) => <ConversationLine key={row.conversationId} row={row} />)}</ul>
    </Section>}
    {done.length > 0 && <div className="crew-inbox-section">
      <button type="button" className="crew-inbox-label crew-inbox-toggle" aria-expanded={showDone} onClick={() => setShowDone(!showDone)}>
        <ChevronRight size={13} data-open={showDone ? "" : undefined} />{t("shellui.common.done")}
      </button>
      {showDone && <ul className="crew-inbox-list">{done.slice(0, 50).map((item) => <InboxItemRow key={item.id} item={item} open={() => openItem(item.id)} reply={() => openItem(item.id)} />)}</ul>}
    </div>}
  </>;
}
