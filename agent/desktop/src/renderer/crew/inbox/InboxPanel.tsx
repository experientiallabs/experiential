import { Fragment, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { CheckCheck, Search, X } from "lucide-react";
import { Badge, IconButton, Segmented } from "../../ui/index.js";
import { FilterBar, headline, itemPasses, NO_FILTER, type InboxFilter } from "./filters.js";
import { useCrewView } from "../view.js";
import { InboxReading } from "./InboxReading.js";
import { InboxThreads } from "./InboxThreads.js";
import { groupItems, matchesSearch, nextAfter, waitingItems } from "./model.js";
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
  const [tab, setTab] = useState<"all" | "mine">("all");
  const [filter, setFilter] = useState<InboxFilter>(NO_FILTER);
  const [opened, setOpened] = useState<string | null>(null);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const shown = useMemo(() => items.filter((item) => itemPasses(item, filter) && matchesSearch(item, query, { sender: senderName(view, item), conversation: chatTitle(view, item.chat) })),
    [items, query, view, filter]);
  // A status of work (working, waiting) is about conversations: the things for you step aside.
  const workStatus = filter.status === "working" || filter.status === "waiting";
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
    {/* One header: the stable title with the sidebar row's count (one count, one cap), Mark all as read, Close. State is said by the sections, never by the title. */}
    <header className="crew-inbox-header">
      <h2>{t("shellui.inbox.title")}<Badge count={count} tone={waiting ? "attention" : "quiet"} /></h2>
      {anyUnread && <IconButton label={t("shellui.inbox.markAllRead")} icon={<CheckCheck size={15} />}
        onClick={() => { inboxActions.readAll(); for (const section of sections) section.markAllRead?.(); }} />}
      <IconButton label={t("crew.editor.close")} icon={<X size={15} />} onClick={close} />
    </header>
    {/* What waits on you, in one line: how many things, or all clear. */}
    <p className="crew-inbox-headline" role="status">{headline(waiting)}</p>
    {current && index >= 0
      ? <InboxReading item={current} index={index} total={ids.length} back={back} settled={settled}
        go={(by) => { const id = ids[index + by]; if (id) setOpened(id); }} />
      : <div ref={list} className="crew-inbox-scroll">
        {/* All, or My work: only what waits on you. */}
        <Segmented<"all" | "mine"> size="sm" label={t("roster.inbox.view")} value={tab} onChange={setTab}
          options={[{ value: "all", label: t("roster.inbox.all") }, { value: "mine", label: t("roster.inbox.mine") }]} />
        <label className="crew-inbox-search">
          <Search size={14} aria-hidden="true" />
          <input ref={search} type="search" aria-label={t("shellui.inbox.search")} placeholder={t("shellui.inbox.search")} value={query} onChange={(event) => setQuery(event.target.value)} />
        </label>
        <FilterBar roster={view.roster} filter={filter} change={setFilter} />
        {query && !shown.length
          ? <p className="crew-inbox-empty">{t("shellui.inbox.noMatch")}</p>
          : <>
            {!workStatus && <section className="crew-inbox-section" aria-label={t("shellui.inbox.forYou")}>
              <h3 className="crew-inbox-label">{t("shellui.inbox.forYou")}</h3>
              {groups.forYou.length
                ? <ul className="crew-inbox-list">{groups.forYou.map((item) => <InboxItemRow key={item.id} item={item} open={() => setOpened(item.id)} reply={() => setOpened(item.id)} />)}</ul>
                : <p className="crew-inbox-empty">{t("shellui.inbox.caughtUp")}</p>}
            </section>}
          </>}
        {!filter.who && !workStatus && sections.filter((section) => (tab === "all" && !filter.status) || section.waitsOnYou).map((section) => <Fragment key={section.id}>{section.render({ view, query, close })}</Fragment>)}
        {tab === "all" && !query && filter.status !== "needs" && <InboxThreads done={groups.done.filter((item) => itemPasses(item, filter))} openItem={setOpened} filter={filter} />}
      </div>}
  </aside>;
}
