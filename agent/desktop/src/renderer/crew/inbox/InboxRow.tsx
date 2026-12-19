import { useState } from "react";
import { Inbox } from "lucide-react";
import { inboxSections } from "../slots/inbox.js";
import { waitingItems } from "./model.js";
import { Badge } from "../../ui/index.js";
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
  // Bold only with a count beside it: what waits on you first, else what is unread.
  const count = waiting || unread;
  // Closing the Inbox from this row hands the selection back (to Home or the chat); the pointer still on the row
  // must not leave a hover fill beside it, so the row stays quiet until the pointer leaves (round 3 M14).
  const [quiet, setQuiet] = useState(false);
  return <button type="button" className="crew-row crew-inbox-row" aria-label={label} aria-pressed={open} data-unread={count > 0 ? "" : undefined}
    data-quiet={quiet ? "" : undefined} onPointerLeave={() => setQuiet(false)} onClick={() => { setQuiet(open); toggle(); }}>
    <Inbox size={16} aria-hidden="true" />
    <span className="crew-inbox-row-name">{t("shellui.inbox.title")}</span>
    <span aria-hidden="true"><Badge count={count} tone={waiting ? "attention" : "quiet"} /></span>
  </button>;
}
