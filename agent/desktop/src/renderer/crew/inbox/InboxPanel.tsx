import { useMemo, useRef, useState, type KeyboardEvent } from "react";
import { Search, X } from "lucide-react";
import { useCrewView } from "../view.js";
import { InboxReading } from "./InboxReading.js";
import { InboxThreads } from "./InboxThreads.js";
import { countLabel, groupItems, headlineCopy, matchesSearch, nextAfter, unreadItems, waitingItems } from "./model.js";
import { InboxItemRow, chatTitle, senderName } from "./parts.js";
import { inboxActions, useInbox } from "./store.js";

/**
 * The Inbox in the window's right panel: what needs the user across every bot, then activity,
 * then the conversations in progress. Opening a row reads it in place (N-247..N-264).
 */
export function InboxPanel({ close }: { close: () => void }) {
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
  const copy = headlineCopy(waiting, unreadItems(items).length);
  const anyUnread = items.some((item) => !item.read && !item.reviewId);
  const current = opened ? items.find((item) => item.id === opened) : undefined;
  const order = current?.done ? groups.done : [...groups.forYou, ...groups.activity];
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

  return <aside className="crew-inbox" aria-label="Inbox" onKeyDown={keys}>
    <header className="crew-inbox-header">
      <h2>Inbox{waiting > 0 && <span className="crew-inbox-count" aria-label={`${waiting} waiting`}>{countLabel(waiting)}</span>}</h2>
      {anyUnread && <button type="button" className="crew-inbox-link" onClick={() => inboxActions.readAll()}>Mark all as read</button>}
      <button type="button" className="icon-button" aria-label="Close" onClick={close}><X size={15} /></button>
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
          <input ref={search} type="search" aria-label="Search inbox" placeholder="Search inbox" value={query} onChange={(event) => setQuery(event.target.value)} />
        </label>
        {query && !shown.length
          ? <p className="crew-inbox-empty">Nothing in the inbox matches.</p>
          : <>
            <section className="crew-inbox-section" aria-label="For you">
              <h3 className="crew-inbox-label">For you{groups.forYou.length > 0 && <span>{groups.forYou.length}</span>}</h3>
              {groups.forYou.length
                ? <ul className="crew-inbox-list">{groups.forYou.map((item) => <InboxItemRow key={item.id} item={item} open={() => setOpened(item.id)} reply={() => setOpened(item.id)} />)}</ul>
                : <p className="crew-inbox-empty">You're all caught up.</p>}
            </section>
            {groups.activity.length > 0 && <section className="crew-inbox-section" aria-label="Activity">
              <h3 className="crew-inbox-label">Activity</h3>
              <ul className="crew-inbox-list">{groups.activity.map((item) => <InboxItemRow key={item.id} item={item} open={() => setOpened(item.id)} reply={() => setOpened(item.id)} />)}</ul>
            </section>}
          </>}
        {!query && <InboxThreads done={groups.done} openItem={setOpened} />}
      </div>}
  </aside>;
}
