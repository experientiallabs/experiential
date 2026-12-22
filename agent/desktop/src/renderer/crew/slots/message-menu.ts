import { refreshTranscript } from "./refresh.js";
import { defineSlot } from "./registry.js";
import type { MessageMenuItem, MessageMenuProps } from "./types.js";

/** Entries of a message's "..." and right-click menu, for bot replies and the person's messages. */
export const messageMenuItems = defineSlot<MessageMenuItem>("message menu item");

/** The entries that apply to one message, in order. */
export function messageMenuEntries(props: MessageMenuProps): MessageMenuItem[] {
  return messageMenuItems.entries().filter((entry) => (entry.appliesTo ?? ["bot", "user"]).includes(props.side) && !entry.hidden?.(props));
}

/** A feature whose `hidden` depends on state outside the turn (a setting) calls this when that state changes. */
export const refreshMessageMenus = refreshTranscript;
