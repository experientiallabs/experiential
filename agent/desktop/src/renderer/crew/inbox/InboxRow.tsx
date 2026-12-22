import { useState } from "react";
import { Inbox } from "lucide-react";
import { inboxSections } from "../slots/inbox.js";
import { waitingElsewhere } from "./model.js";
import { useCrewView } from "../view.js";
import { useCrewShell } from "../shell.js";
import { useWorkspaceOpen, useWorkspacePageOpen } from "../workspace/store.js";
import { Badge } from "../../ui/index.js";
import { useInbox } from "./store.js";
import { useT } from "../locales/use-locale.js";

/**
 * The sidebar's Inbox row, the window's one way into the Inbox. Its count is what needs the user and
 * is not on screen already (an approval in the open chat is answered there), the same set Home's line
 * reads; ordinary replies only make the row bold, they never add to the count (N-245).
 */
export function InboxRow({ open, toggle }: { open: boolean; toggle: () => void }) {
  const t = useT();
  const items = useInbox();
  const view = useCrewView();
  const shell = useCrewShell();
  // The open chat is on screen only while no page or the Inbox covers it.
  const workspaceOpen = useWorkspaceOpen(), pageOpen = useWorkspacePageOpen();
  const covered = workspaceOpen || pageOpen || shell.inboxOpen;
  const waiting = waitingElsewhere(items, covered ? null : view.conversationId).length;
  // Each section's unread hook runs on every render, in registration order.
  const unread = inboxSections.entries().map((section) => section.useUnread?.() ?? 0).reduce((sum, count) => sum + count, 0);
  const label = waiting > 0 ? t("shellui.inbox.rowWaiting", { count: waiting }) : unread > 0 ? t("shellui.inbox.rowUnread", { count: unread }) : t("shellui.inbox.title");
  // The count is only what waits on you; unread notifications make the row bold without a number.
  const count = waiting;
  // Closing the Inbox from this row hands the selection back (to Home or the chat); the pointer still on the row
  // must not leave a hover fill beside it, so the row stays quiet until the pointer leaves (round 3 M14).
  const [quiet, setQuiet] = useState(false);
  return <button type="button" className="crew-row crew-inbox-row" aria-label={label} aria-pressed={open} data-unread={waiting > 0 || unread > 0 ? "" : undefined}
    data-quiet={quiet ? "" : undefined} onPointerLeave={() => setQuiet(false)} onClick={() => { setQuiet(open); toggle(); }}>
    <Inbox size={16} aria-hidden="true" />
    <span className="crew-inbox-row-name">{t("shellui.inbox.title")}</span>
    <span aria-hidden="true"><Badge count={count} tone="attention" /></span>
  </button>;
}
