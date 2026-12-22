import { useSyncExternalStore } from "react";
import type { InboxApi } from "../../../../main/crew-features/inbox/index.js";
import { crewFeature } from "../../view.js";

export const INBOX = "inbox";
export const inbox = crewFeature<InboxApi>(INBOX);

/** A tiny observable value for the inbox's window state (the divider). */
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
