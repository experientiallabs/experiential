import { useSyncExternalStore } from "react";

/**
 * The transcript reads features' slot answers (menu entries, timeline rows) while it renders. A
 * feature whose answer depends on state outside the turns (a setting, a call record) calls
 * `refreshTranscript` when that state changes.
 */
let version = 0;
const listeners = new Set<() => void>();
export function refreshTranscript(): void { version += 1; for (const listener of listeners) listener(); }
export function useTranscriptVersion(): number {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; }, () => version);
}
