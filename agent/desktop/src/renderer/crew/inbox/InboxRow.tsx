import { Inbox } from "lucide-react";
import { countLabel, unreadItems, waitingItems } from "./model.js";
import { useInbox } from "./store.js";

/** The sidebar's Inbox row: a quiet count of what needs the user, bold on new activity (N-245). */
export function InboxRow({ open, toggle }: { open: boolean; toggle: () => void }) {
  const items = useInbox();
  const waiting = waitingItems(items).length;
  const unread = unreadItems(items).length > 0;
  const label = waiting > 0 ? `Inbox, ${waiting} waiting` : unread ? "Inbox, new activity" : "Inbox";
  return <button type="button" className="crew-row crew-inbox-row" aria-label={label} aria-pressed={open} data-unread={unread ? "" : undefined} onClick={toggle}>
    <Inbox size={16} aria-hidden="true" />
    <span className="crew-inbox-row-name">Inbox</span>
    {waiting > 0 && <span className="crew-inbox-row-count" aria-hidden="true">{countLabel(waiting)}</span>}
  </button>;
}
