import { useState, type KeyboardEvent } from "react";
import { ThreadChipMark } from "../../slots/ThreadChip.js";
import { Plus } from "lucide-react";
import type { CrewChannel } from "../../../../shared.js";
import type { ThreadSummary } from "../../../../crew-rooms.js";
import { IconButton } from "../../../ui/index.js";
import { sameChat, shortTime } from "../../shell.js";
import type { CrewView } from "../../slots/types.js";
import { useT } from "../../locales/use-locale.js";
import { threadName } from "./model.js";
import { reloadThreads, roomsApi, useThreads } from "./store.js";

const chatOf = (channel: CrewChannel, thread: ThreadSummary) =>
  ({ kind: "channel" as const, id: channel.id, ...(thread.conversationId === channel.conversationId ? {} : { thread: thread.conversationId }) });

function ThreadRow({ channel, thread, view, meta, tone }: { channel: CrewChannel; thread: ThreadSummary; view: CrewView; meta: string; tone?: "approval" }) {
  const chat = chatOf(channel, thread);
  const current = sameChat(view.selected?.thread === channel.conversationId ? { kind: "channel", id: channel.id } : view.selected, chat);
  return <li>
    <button type="button" className="crew-bp-row" aria-current={current ? "page" : undefined} onClick={() => view.select(chat)}>
      <span className="crew-bp-row-title">{threadName(thread)}</span>
      {thread.working && <span className="crew-bp-dot" aria-hidden="true" />}
      <ThreadChipMark conversationId={thread.conversationId} />
      <span className="crew-bp-row-meta" data-tone={tone}>{meta}</span>
    </button>
  </li>;
}

/** What the channel is doing: threads a member works in or that wait for you, then the last ones it finished. */
export function ChannelActivity({ channel, view }: { channel: CrewChannel; view: CrewView }) {
  const t = useT();
  const threads = useThreads(channel.id);
  const list = Array.isArray(threads) ? threads.filter((thread) => !thread.archivedAt) : [];
  const nameOf = (id: string | undefined) => view.roster.bots.find((bot) => bot.id === id)?.name;
  const now = list.filter((thread) => thread.working || thread.waiting);
  const recent = list.filter((thread) => !now.includes(thread) && thread.lastAt > 0).sort((a, b) => b.lastAt - a.lastAt).slice(0, 3);
  if (threads === "failed") return <p className="crew-bp-empty" data-tone="danger">{t("shellui.channel.threadsFailed")}</p>;
  return <div className="crew-bp-stack">
    {!now.length && <p className="crew-bp-empty">{t("shellui.activity.empty")}</p>}
    {now.length > 0 && <section aria-label={t("shellui.home.workingNow")}>
      <h3>{t("shellui.activity.now")}</h3>
      <ul className="crew-bp-list">{now.map((thread) => <ThreadRow key={thread.conversationId} channel={channel} thread={thread} view={view}
        tone={thread.waiting ? "approval" : undefined}
        meta={thread.waiting ? t("shellui.activity.approval") : t("teams.rooms.faceWorking", { name: nameOf(thread.working) ?? t("shellui.status.working") })} />)}</ul>
    </section>}
    {recent.length > 0 && <section aria-label={t("shellui.home.recent")}>
      <h3>{t("shellui.home.recent")}</h3>
      <ul className="crew-bp-list">{recent.map((thread) => <ThreadRow key={thread.conversationId} channel={channel} thread={thread} view={view} meta={shortTime(thread.lastAt)} />)}</ul>
    </section>}
  </div>;
}

/** The channel's threads: search, New thread, the main thread then the rest newest first; archived folded. */
export function ChannelThreads({ channel, view }: { channel: CrewChannel; view: CrewView }) {
  const t = useT();
  const threads = useThreads(channel.id);
  const [query, setQuery] = useState("");
  const [archivedShown, setArchivedShown] = useState(false);
  const list = Array.isArray(threads) ? threads : [];
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const matching = list.filter((thread) => words.every((word) => threadName(thread).toLowerCase().includes(word)));
  const order = (a: ThreadSummary, b: ThreadSummary) => Number(b.main) - Number(a.main) || b.lastAt - a.lastAt;
  const open = matching.filter((thread) => !thread.archivedAt).sort(order), archived = matching.filter((thread) => thread.archivedAt).sort(order);
  const searching = words.length > 0;
  const meta = (thread: ThreadSummary) => thread.waiting ? t("shellui.threads.needsApproval") : thread.working ? t("shellui.inbox.status.working") : shortTime(thread.lastAt || null);
  function create() {
    void roomsApi.newThread(channel.id).then((made) => { reloadThreads(channel.id); view.select({ kind: "channel", id: channel.id, thread: made.conversationId }); },
      (error: Error) => view.report(error.message));
  }
  function keys(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === "Escape" && query) { event.preventDefault(); event.stopPropagation(); setQuery(""); }
  }
  return <div className="crew-bp-stack">
    <div className="crew-bp-toolbar">
      <input type="search" className="crew-bp-search" placeholder={t("shellui.threads.search")} aria-label={t("shellui.threads.searchNamed", { name: channel.name })}
        value={query} onChange={(event) => setQuery(event.target.value)} onKeyDown={keys} />
      <IconButton label={t("teams.rooms.newThread")} icon={<Plus size={15} />} onClick={create} />
    </div>
    {threads === "failed" ? <p className="crew-bp-empty" data-tone="danger">{t("shellui.channel.threadsFailed")}</p>
      : open.length ? <ul className="crew-bp-list" aria-label={t("shellui.panel.tab.threads")}>
        {open.map((thread) => <ThreadRow key={thread.conversationId} channel={channel} thread={thread} view={view} meta={meta(thread)} tone={thread.waiting ? "approval" : undefined} />)}
      </ul> : threads !== null && <p className="crew-bp-empty">{searching ? t("shellui.threads.noMatch", { query: query.trim() }) : t("shellui.threads.none")}</p>}
    {archived.length > 0 && <>
      {!searching && <button type="button" className="crew-bp-toggle" aria-expanded={archivedShown} onClick={() => setArchivedShown((value) => !value)}>
        {archivedShown ? t("shellui.threads.hideArchived") : t("shellui.threads.showArchivedPlain")}</button>}
      {(archivedShown || searching) && <ul className="crew-bp-list" aria-label={t("shellui.threads.archivedList")}>
        {archived.map((thread) => <ThreadRow key={thread.conversationId} channel={channel} thread={thread} view={view} meta={shortTime(thread.lastAt || null)} />)}
      </ul>}
    </>}
  </div>;
}
