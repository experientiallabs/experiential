import { useSyncExternalStore } from "react";
import { defineSlot } from "./registry.js";
import type { MessageMenuItem, MessageMenuProps } from "./types.js";

/** Entries of a message's "..." and right-click menu, for bot replies and the person's messages. */
export const messageMenuItems = defineSlot<MessageMenuItem>("message menu item");

/** The entries that apply to one message, in order. */
export function messageMenuEntries(props: MessageMenuProps): MessageMenuItem[] {
  return messageMenuItems.entries().filter((entry) => (entry.appliesTo ?? ["bot", "user"]).includes(props.side) && !entry.hidden?.(props));
}

/**
 * A message menu reads `hidden` when the transcript renders. A feature whose `hidden` depends on
 * state outside the turn (a setting) calls `refreshMessageMenus` when that state changes.
 */
let version = 0;
const listeners = new Set<() => void>();
export function refreshMessageMenus(): void { version += 1; for (const listener of listeners) listener(); }
export function useMessageMenusVersion(): number {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; }, () => version);
}
