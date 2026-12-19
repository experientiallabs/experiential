import type { CrewInboxItem } from "../../../shared.js";
import { shortTime, useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { SenderAvatar, senderName } from "./parts.js";
import { itemWords, reasonWord, waitingItems } from "./model.js";
import { RowAvatar, useConversationRows } from "./InboxThreads.js";
import { useInbox } from "./store.js";
import { t, useT } from "../locales/use-locale.js";
import { useHomeFacts } from "../../home-facts.js";

/** The time-of-day greeting in the window's language, with the person's first name when it is known. */
function greeting(name: string | null, now = new Date()): string {
  const hour = now.getHours();
  const words = t(hour < 5 ? "shellui.home.evening" : hour < 12 ? "shellui.home.morning" : hour < 18 ? "shellui.home.afternoon" : "shellui.home.evening");
  return name ? `${words}, ${name}` : words;
}

/** A waiting item as one line that opens it in the Inbox; the Inbox is where it is answered. */
function NeedsYou({ item, openInbox }: { item: CrewInboxItem; openInbox(): void }) {
  const view = useCrewView();
  return <li>
    <button type="button" className="crew-home-row" onClick={openInbox}>
      <SenderAvatar item={item} size={24} />
      <span className="crew-home-row-title">{itemWords(item).headline}<span> · {senderName(view, item)}</span></span>
      <span className="crew-home-row-meta" data-tone="waiting">{reasonWord(item.kind)}</span>
    </button>
  </li>;
}

/** The window's home when no chat is open: what needs the user, what runs now, recent conversations. */
export function CrewHome({ openInbox }: { openInbox: () => void }) {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const waiting = waitingItems(useInbox());
  const rows = useConversationRows();
  const working = rows.filter((row) => row.status === "working");
  const recent = rows.filter((row) => row.status !== "working").slice(0, 6);
  const facts = useHomeFacts({}, view.state.account?.label);
  const line = waiting.length === 0 ? t("shellui.home.nothing") : waiting.length === 1 ? t("shellui.home.oneThing") : t("shellui.home.needsYouCount", { count: waiting.length });
  return <section className="crew-home" aria-label={t("shellui.home.label")}>
    <div className="crew-home-inner">
      {/* Held invisible for the moment the name takes to read, so the greeting does not change under the reader. */}
      <h1 className={facts === undefined ? "crew-home-greeting invisible" : "crew-home-greeting"}>{greeting(facts?.firstName ?? null)}</h1>
      <p className="crew-home-sub">{line}</p>

      {waiting.length > 0 && <div className="crew-home-block">
        <div className="crew-home-blockhead"><h2>{t("shellui.home.needsYou")}</h2><button type="button" className="crew-inbox-link" onClick={openInbox}>{t("shellui.home.openInbox")}</button></div>
        <ul>{waiting.slice(0, 3).map((item) => <NeedsYou key={item.id} item={item} openInbox={openInbox} />)}</ul>
      </div>}

      {working.length > 0 && <div className="crew-home-block">
        <div className="crew-home-blockhead"><h2>{t("shellui.home.workingNow")}</h2></div>
        <ul>{working.map((row) => <li key={row.conversationId}>
          <button type="button" className="crew-home-row" onClick={() => view.select(row.chat)}>
            <RowAvatar row={row} />
            <span className="crew-home-row-title">{row.title}</span>
            <span className="crew-home-row-meta">{shell.status(row.chat).step ?? t("shellui.status.working")}</span>
          </button>
        </li>)}</ul>
      </div>}

      {recent.length > 0 && <div className="crew-home-block">
        <div className="crew-home-blockhead"><h2>{t("shellui.home.recent")}</h2>{waiting.length === 0 && <button type="button" className="crew-inbox-link" onClick={openInbox}>{t("shellui.home.openInbox")}</button>}</div>
        <ul>{recent.map((row) => <li key={row.conversationId}>
          <button type="button" className="crew-home-row" onClick={() => view.select(row.chat)}>
            <RowAvatar row={row} />
            <span className="crew-home-row-title">{row.title}{row.title !== row.ownerName && <span> · {row.ownerName}</span>}</span>
            <span className="crew-home-row-meta">{shortTime(row.updatedAt)}</span>
          </button>
        </li>)}</ul>
      </div>}
    </div>
  </section>;
}
