import { Fragment, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { Search, X } from "lucide-react";
import { useCrewView } from "../view.js";
import { InboxReading } from "./InboxReading.js";
import { InboxThreads } from "./InboxThreads.js";
import { countLabel, groupItems, headlineCopy, matchesSearch, nextAfter, waitingItems } from "./model.js";
import { InboxItemRow, chatTitle, senderName } from "./parts.js";
import { inboxActions, useInbox } from "./store.js";
import { inboxSections } from "../slots/inbox.js";
import { useT } from "../locales/use-locale.js";

/**
 * The Inbox in the window's right panel, the window's one inbox: what needs the user across every
 * bot (read and answered in place, N-247..N-264), then the sections features add (the notification
 * feed of replies, problems and spend), then the conversations in progress.
 */
export function InboxPanel({ close }: { close: () => void }) {
  const t = useT();
  const view = useCrewView();
  const items = useInbox();
  const [query, setQuery] = useState("");
  const [opened, setOpened] = useState<string | null>(null);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const shown = useMemo(() => items.filter((item) => matchesSearch(item, query, { sender: senderName(view, item), conversation: chatTitle(view, item.chat) })),
    [items, query, view]);
  const groups = groupItems(shown);
  const waiting = waitingItems(items).length;
  const sections = inboxSections.entries();
  // Each section's unread hook runs on every render, in registration order.
  const sectionUnread = sections.map((section) => section.useUnread?.() ?? 0);
  const copy = headlineCopy(waiting, sectionUnread.reduce((sum, count) => sum + count, 0));
  const anyUnread = groups.forYou.some((item) => !item.read && !item.reviewId) || sectionUnread.some((count) => count > 0);
  const current = opened ? items.find((item) => item.id === opened) : undefined;
  const order = current?.done ? groups.done : groups.forYou;
  const ids = order.map((item) => item.id);
  const index = current ? ids.indexOf(current.id) : -1;

  function back() {
    const id = opened;
    setOpened(null);
    requestAnimationFrame(() => list.current?.querySelector<HTMLElement>(`[data-item="${id}"] button`)?.focus());
  }
  function settled() {
    if (!current) return;
    const next = nextAfter(ids, current.id);
    if (next) setOpened(next); else back();
  }
  function keys(event: KeyboardEvent<HTMLElement>) {
    if (event.key !== "Escape" || event.defaultPrevented) return;
    event.preventDefault();
    if (current) back();
    else if (query) { setQuery(""); search.current?.focus(); }
    else close();
  }

  return <aside className="crew-inbox" aria-label={t("shellui.inbox.title")} onKeyDown={keys}>
    <header className="crew-inbox-header">
      <h2>{t("shellui.inbox.title")}{waiting > 0 && <span className="crew-inbox-count" aria-label={t("shellui.app.waiting", { count: waiting })}>{countLabel(waiting)}</span>}</h2>
      {anyUnread && <button type="button" className="crew-inbox-link" onClick={() => { inboxActions.readAll(); for (const section of sections) section.markAllRead?.(); }}>{t("shellui.inbox.markAllRead")}</button>}
      <button type="button" className="icon-button" aria-label={t("crew.editor.close")} onClick={close}><X size={15} /></button>
    </header>
    {current && index >= 0
      ? <InboxReading item={current} index={index} total={ids.length} back={back} settled={settled}
        go={(by) => { const id = ids[index + by]; if (id) setOpened(id); }} />
      : <div ref={list} className="crew-inbox-scroll">
        <div className="crew-inbox-headline-block">
          <p className="crew-inbox-title">{copy.title}</p>
          <p className="crew-inbox-hint">{copy.hint}</p>
        </div>
        <label className="crew-inbox-search">
          <Search size={14} aria-hidden="true" />
          <input ref={search} type="search" aria-label={t("shellui.inbox.search")} placeholder={t("shellui.inbox.search")} value={query} onChange={(event) => setQuery(event.target.value)} />
        </label>
        {query && !shown.length
          ? <p className="crew-inbox-empty">{t("shellui.inbox.noMatch")}</p>
          : <>
            <section className="crew-inbox-section" aria-label={t("shellui.inbox.forYou")}>
              <h3 className="crew-inbox-label">{t("shellui.inbox.forYou")}{groups.forYou.length > 0 && <span>{groups.forYou.length}</span>}</h3>
              {groups.forYou.length
                ? <ul className="crew-inbox-list">{groups.forYou.map((item) => <InboxItemRow key={item.id} item={item} open={() => setOpened(item.id)} reply={() => setOpened(item.id)} />)}</ul>
                : <p className="crew-inbox-empty">{t("shellui.inbox.caughtUp")}</p>}
            </section>
          </>}
        {sections.map((section) => <Fragment key={section.id}>{section.render({ view, query, close })}</Fragment>)}
        {!query && <InboxThreads done={groups.done} openItem={setOpened} />}
      </div>}
  </aside>;
}
