import { Inbox } from "lucide-react";
import { inboxSections } from "../slots/inbox.js";
import { countLabel, waitingItems } from "./model.js";
import { useInbox } from "./store.js";
import { useT } from "../locales/use-locale.js";

/**
 * The sidebar's Inbox row, the window's one way into the Inbox: a quiet count of what needs the
 * user, bold while notifications are unread (N-245).
 */
export function InboxRow({ open, toggle }: { open: boolean; toggle: () => void }) {
  const t = useT();
  const items = useInbox();
  const waiting = waitingItems(items).length;
  // Each section's unread hook runs on every render, in registration order.
  const unread = inboxSections.entries().map((section) => section.useUnread?.() ?? 0).reduce((sum, count) => sum + count, 0);
  const label = waiting > 0 ? t("shellui.inbox.rowWaiting", { count: waiting }) : unread > 0 ? t("shellui.inbox.rowUnread", { count: unread }) : t("shellui.inbox.title");
  return <button type="button" className="crew-row crew-inbox-row" aria-label={label} aria-pressed={open} data-unread={unread > 0 ? "" : undefined} onClick={toggle}>
    <Inbox size={16} aria-hidden="true" />
    <span className="crew-inbox-row-name">{t("shellui.inbox.title")}</span>
    {waiting > 0 && <span className="crew-inbox-row-count" aria-hidden="true">{countLabel(waiting)}</span>}
  </button>;
}
