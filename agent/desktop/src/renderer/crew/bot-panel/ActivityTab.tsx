import { Fragment, useState } from "react";
import { Plus } from "lucide-react";
import { IconButton } from "../../ui/index.js";
import type { CrewBot } from "../../../shared.js";
import { sameChat, shortTime, useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { botThreads, filterThreads, oneLine, recentThreads } from "./model.js";
import { QueueItemActions, useQueueReason } from "./QueueStrip.js";
import { activityCards } from "../slots/activity-cards.js";
import { useT } from "../locales/use-locale.js";

/** What the bot is doing now, what waits for it, and what it finished last. */
export function ActivityTab({ bot }: { bot: CrewBot }) {
  const t = useT();
  const shell = useCrewShell();
  const view = useCrewView();
  const reason = useQueueReason();
  const { open } = botThreads(bot, view.state.conversations);
  const now = open.map((row) => ({ row, status: shell.status(row.chat) })).filter(({ status }) => status.working || status.awaitingApproval);
  // The open chat's waiting messages live in its message box; this lists only the bot's other threads'.
  const waiting = shell.queue.filter((item) => item.botId === bot.id && item.conversationId !== view.conversationId);
  const recent = recentThreads(open, (row) => now.some((entry) => entry.row.conversationId === row.conversationId));
  const titleOf = (conversationId: string) => open.find((row) => row.conversationId === conversationId)?.title;
  const [query, setQuery] = useState("");
  const shown = (query.trim() ? filterThreads(open, query) : recent.length ? recent : open).slice(0, 3);
  return <div className="crew-bp-stack">
    {!now.length && !waiting.length && <p className="crew-bp-empty">{t("shellui.activity.empty")}</p>}
    {now.length > 0 && <section aria-label={t("shellui.home.workingNow")}>
      <h3>{t("shellui.activity.now")}</h3>
      <ul className="crew-bp-list">{now.map(({ row, status }) => <li key={row.conversationId}>
        <button type="button" className="crew-bp-row" aria-current={sameChat(view.selected, row.chat) ? "page" : undefined} onClick={() => view.select(row.chat)}>
          <span className="crew-bp-row-title">{row.title}</span>
          <span className="crew-bp-row-meta" data-tone={status.awaitingApproval ? "approval" : undefined}>
            {status.awaitingApproval ? t("shellui.activity.approval") : status.step ?? t("shellui.status.working")}</span>
        </button>
      </li>)}</ul>
    </section>}
    {waiting.length > 0 && <section aria-label={t("shellui.activity.waitingToStart")}>
      <h3>{t("shellui.inbox.status.waiting")}</h3>
      <ul className="crew-bp-list">{waiting.map((item) => <li key={item.id} className="crew-bp-waiting">
        <span className="crew-bp-row-title" title={item.prompt}>{oneLine(item.prompt)}</span>
        <span className="crew-bp-row-meta" data-tone={item.reason === "failed" ? "danger" : undefined}>
          {reason(item)}{titleOf(item.conversationId) && open.length > 1 ? ` · ${titleOf(item.conversationId)}` : ""}</span>
        <QueueItemActions item={item} />
      </li>)}</ul>
    </section>}
    {/* The bot's threads at a glance: three recent ones (or the ones a search finds), a search and a new thread. */}
    {open.length > 0 && <section aria-label={t("shellui.panel.tab.threads")}>
      <div className="crew-bp-card-head">
        <h3>{t("shellui.panel.tab.threads")}</h3>
        <input type="search" className="crew-bp-search" placeholder={t("shellui.threads.search")} aria-label={t("shellui.threads.searchNamed", { name: bot.name })}
          value={query} onChange={(event) => setQuery(event.target.value)} />
        <IconButton label={t("shellui.threads.new")} icon={<Plus size={15} />} onClick={() => void shell.newThread(bot.id)} />
      </div>
      {!shown.length && <p className="crew-bp-empty">{t("shellui.threads.noMatch", { query: query.trim() })}</p>}
      <ul className="crew-bp-list">{shown.map((row) => <li key={row.conversationId}>
        <button type="button" className="crew-bp-row" aria-current={sameChat(view.selected, row.chat) ? "page" : undefined} onClick={() => view.select(row.chat)}>
          <span className="crew-bp-row-title">{row.title}</span>
          <span className="crew-bp-row-meta">{shortTime(row.updatedAt)}</span>
        </button>
      </li>)}</ul>
    </section>}
    {activityCards.entries().map((card) => <Fragment key={card.id}>{card.render({ bot, view })}</Fragment>)}
  </div>;
}
