import { defineSlot } from "./registry.js";
import type { ProfileTab } from "./types.js";

/** Crew's profile tabs. A feature calls `profileTabs.register(...)` from its own file. */
export const profileTabs = defineSlot<ProfileTab>("profile tab");

type OpenListener = (id: string) => void;
const openListeners = new Set<OpenListener>();
/**
 * Shows the right-hand panel and opens a profile tab of the open chat ("about" or a registered
 * tab id). Features call it from menu items, cards and header marks.
 */
export function openProfileTab(id: string): void {
  for (const listener of openListeners) listener(id);
}
/** For the panel and the window layout: hears `openProfileTab`. Returns the unsubscribe. */
export function onOpenProfileTab(listener: OpenListener): () => void {
  openListeners.add(listener);
  return () => { openListeners.delete(listener); };
}
