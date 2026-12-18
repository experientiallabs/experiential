import { useSyncExternalStore } from "react";
import type { InboxApi } from "../../../../main/crew-features/inbox/index.js";
import { crewFeature } from "../../view.js";

export const INBOX = "inbox";
export const inbox = crewFeature<InboxApi>(INBOX);

/** A tiny observable value for the inbox's window state (the drawer, the divider, the tour). */
export function observable<T>(initial: T) {
  let value = initial;
  const listeners = new Set<() => void>();
  const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; };
  return {
    get: () => value,
    set(next: T) { if (Object.is(next, value)) return; value = next; for (const listener of listeners) listener(); },
    use: (): T => useSyncExternalStore(subscribe, () => value),
  };
}

/** Whether the notifications drawer is open. */
export const drawerOpen = observable(false);
/** Whether the keyboard shortcuts dialog is open. */
export const shortcutsOpen = observable(false);
/** A replay of the tour the person asked for (a counter, so each request starts it again). */
export const tourRequests = observable(0);
/** The open conversation's first unseen run, shown with a "New" divider until the person leaves. */
export const unseenRun = observable<{ conversationId: string; runId: string } | null>(null);

/** Cmd on a Mac, Ctrl elsewhere; either works everywhere. */
export const commandKey = (event: KeyboardEvent) => event.metaKey || event.ctrlKey;
export const isMac = () => typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

/** Closes the settings sheet, which would cover what the person asked for. */
export function closeSettingsSheet(): void {
  document.querySelector<HTMLDialogElement>("dialog.settings-sheet[open]")?.close();
}
