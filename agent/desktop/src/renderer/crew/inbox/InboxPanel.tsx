import { Fragment, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { MoreHorizontal, Search, X } from "lucide-react";
import { IconButton } from "../../ui/index.js";
import { ChatMenu } from "../ChatMenu.js";
import { useCrewView } from "../view.js";
import { InboxReading } from "./InboxReading.js";
import { InboxThreads } from "./InboxThreads.js";
import { countLabel, groupItems, matchesSearch, nextAfter, waitingItems } from "./model.js";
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
  const [menu, setMenu] = useState<{ left: number; top: number; right: number; bottom: number } | null>(null);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const shown = useMemo(() => items.filter((item) => matchesSearch(item, query, { sender: senderName(view, item), conversation: chatTitle(view, item.chat) })),
    [items, query, view]);
  const groups = groupItems(shown);
  const waiting = waitingItems(items).length;
  const sections = inboxSections.entries();
  // Each section's unread hook runs on every render, in registration order.
  const sectionUnread = sections.map((section) => section.useUnread?.() ?? 0);
  // The title stays "Inbox"; what waits on the person (else what is unread) is its muted count.
  const count = waiting || sectionUnread.reduce((sum, value) => sum + value, 0);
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
    {/* One header: the stable title with its count, a menu, Close. State is said by the sections, never by the title. */}
    <header className="crew-inbox-header">
      <h2>{t("shellui.inbox.title")}{count > 0 && <span className="crew-inbox-count">{countLabel(count)}</span>}</h2>
      {anyUnread && <IconButton label={t("shellui.profile.more")} icon={<MoreHorizontal size={15} />} aria-haspopup="menu" aria-expanded={!!menu}
        onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu(menu ? null : { left: box.left, top: box.top, right: box.right, bottom: box.bottom }); }} />}
      <IconButton label={t("crew.editor.close")} icon={<X size={15} />} onClick={close} />
    </header>
    {menu && <ChatMenu label={t("shellui.inbox.title")} at={menu} align="end" close={() => setMenu(null)} actions={[
      { id: "read-all", label: t("shellui.inbox.markAllRead"), run: () => { inboxActions.readAll(); for (const section of sections) section.markAllRead?.(); } },
    ]} />}
    {current && index >= 0
      ? <InboxReading item={current} index={index} total={ids.length} back={back} settled={settled}
        go={(by) => { const id = ids[index + by]; if (id) setOpened(id); }} />
      : <div ref={list} className="crew-inbox-scroll">
        <label className="crew-inbox-search">
          <Search size={14} aria-hidden="true" />
          <input ref={search} type="search" aria-label={t("shellui.inbox.search")} placeholder={t("shellui.inbox.search")} value={query} onChange={(event) => setQuery(event.target.value)} />
        </label>
        {query && !shown.length
          ? <p className="crew-inbox-empty">{t("shellui.inbox.noMatch")}</p>
          : <>
            <section className="crew-inbox-section" aria-label={t("shellui.inbox.forYou")}>
              <h3 className="crew-inbox-label">{t("shellui.inbox.forYou")}</h3>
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
