import type { ReactNode } from "react";
import { defineSlot } from "./registry.js";
import type { CrewView } from "./types.js";

/**
 * A section of the Inbox panel, below what needs the person (questions, approvals, messages,
 * problems): the shell's notification feed, for example. The Inbox is the window's one place for
 * both; there is no second drawer.
 */
export interface InboxSection {
  id: string;
  order?: number;
  /** `query` is the panel's search; `close` hides the panel (after opening a chat, say). */
  render(props: { view: CrewView; query: string; close(): void }): ReactNode;
  /** A hook: how many of the section's entries are unread, for the sidebar row and Mark all as read. */
  useUnread?(): number;
  /** Marks the section's entries read when the person marks the whole Inbox read. */
  markAllRead?(): void;
  /** What it lists waits on the person (sign-ins): it stays under My work too. */
  waitsOnYou?: boolean;
}

/** The Inbox panel's sections. A feature calls `inboxSections.register(...)` from its own file. */
export const inboxSections = defineSlot<InboxSection>("inbox section");
