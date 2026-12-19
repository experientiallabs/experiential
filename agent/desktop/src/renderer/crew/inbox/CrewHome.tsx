import { useState } from "react";
import { X } from "lucide-react";
import type { CrewInboxItem } from "../../../shared.js";
import { shortTime, useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { InboxCaption, decide, message, openInChat } from "./parts.js";
import { reasonWord, waitingItems } from "./model.js";
import { useConversationRows } from "./InboxThreads.js";
import { inboxActions, useInbox } from "./store.js";
import { t, useT } from "../locales/use-locale.js";
import { useHomeFacts } from "../../home-facts.js";

const HOME_LINE_KEY = "crew.homeLine.inbox.v1";
/** The time-of-day greeting in the window's language, with the person's first name when it is known. */
function greeting(name: string | null, now = new Date()): string {
  const hour = now.getHours();
  const words = t(hour < 5 ? "shellui.home.evening" : hour < 12 ? "shellui.home.morning" : hour < 18 ? "shellui.home.afternoon" : "shellui.home.evening");
  return name ? `${words}, ${name}` : words;
}

/** A one-time strip introducing the inbox; the dismissal is remembered on this computer (N-274). */
export function HomeLine() {
  const t = useT();
  const [shown, setShown] = useState(() => { try { return localStorage.getItem(HOME_LINE_KEY) !== "dismissed"; } catch { return true; } });
  if (!shown) return null;
  const dismiss = () => { setShown(false); try { localStorage.setItem(HOME_LINE_KEY, "dismissed"); } catch { /* Shown again next time. */ } };
  return <div className="crew-home-line" role="note">
    <span>{t("shellui.home.inboxLine")}</span>
    <button type="button" className="icon-button" aria-label={t("shellui.toast.dismiss")} onClick={dismiss}><X size={14} /></button>
  </div>;
}

/** A waiting item with its answer inline: up to three choices, or an approval's two buttons. */
function NeedsYou({ item }: { item: CrewInboxItem }) {
  const t = useT();
  const view = useCrewView();
  const [sending, setSending] = useState(false);
  async function answer(option: string) {
    setSending(true);
    try { await window.desktop.crew.send(item.chat, option); inboxActions.done(item.id); }
    catch (error) { view.report(message(error)); }
    finally { setSending(false); }
  }
  const options = item.kind === "asked" && item.options && item.options.length <= 3 ? item.options : null;
  return <li className="crew-home-item">
    <InboxCaption item={item} />
    <p className="crew-home-headline"><strong>{reasonWord(item.kind)}</strong> {item.headline}</p>
    <div className="crew-inbox-buttons">
      {options?.map((option) => <button key={option} type="button" className="button" disabled={sending} onClick={() => void answer(option)}>{option}</button>)}
      {item.kind === "approval" && <>
        <button type="button" className="button primary" onClick={() => decide(view, item, "allow-once")}>{t("shellui.inbox.approve")}</button>
        <button type="button" className="button" onClick={() => decide(view, item, "deny")}>{t("shellui.inbox.decline")}</button>
      </>}
      {!options && item.kind !== "approval" && <button type="button" className="button" onClick={() => openInChat(view, item)}>{item.kind === "asked" ? t("shellui.inbox.reply") : t("shellui.inbox.openInChat")}</button>}
    </div>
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
      <HomeLine />
      {/* Held invisible for the moment the name takes to read, so the greeting does not change under the reader. */}
      <h1 className={facts === undefined ? "crew-home-greeting invisible" : "crew-home-greeting"}>{greeting(facts?.firstName ?? null)}</h1>
      <p className="crew-home-sub">{line}</p>

      {waiting.length > 0 && <div className="crew-home-block">
        <div className="crew-home-blockhead"><h2>{t("shellui.home.needsYou")}</h2><button type="button" className="crew-inbox-link" onClick={openInbox}>{t("shellui.home.openInbox")}</button></div>
        <ul>{waiting.slice(0, 3).map((item) => <NeedsYou key={item.id} item={item} />)}</ul>
      </div>}

      {working.length > 0 && <div className="crew-home-block">
        <div className="crew-home-blockhead"><h2>{t("shellui.home.workingNow")}</h2></div>
        <ul>{working.map((row) => <li key={row.conversationId}>
          <button type="button" className="crew-home-row" onClick={() => view.select(row.chat)}>
            <span className="crew-home-row-title">{row.title}</span>
            <span className="crew-home-row-meta">{shell.status(row.chat).step ?? t("shellui.status.working")}</span>
          </button>
        </li>)}</ul>
      </div>}

      {recent.length > 0 && <div className="crew-home-block">
        <div className="crew-home-blockhead"><h2>{t("shellui.home.recent")}</h2>{waiting.length === 0 && <button type="button" className="crew-inbox-link" onClick={openInbox}>{t("shellui.home.openInbox")}</button>}</div>
        <ul>{recent.map((row) => <li key={row.conversationId}>
          <button type="button" className="crew-home-row" onClick={() => view.select(row.chat)}>
            <span className="crew-home-row-title">{row.title}{row.title !== row.ownerName && <span> · {row.ownerName}</span>}</span>
            <span className="crew-home-row-meta">{shortTime(row.updatedAt)}</span>
          </button>
        </li>)}</ul>
      </div>}
    </div>
  </section>;
}
