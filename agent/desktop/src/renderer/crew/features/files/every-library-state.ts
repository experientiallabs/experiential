import { useSyncExternalStore } from "react";

/** Whether the every-bot library dialog is open (its button in a bot's Library, and the command palette). */
let open = false;
const listeners = new Set<() => void>();
const set = (next: boolean) => { open = next; for (const listener of listeners) listener(); };
export const openEveryLibrary = () => set(true);
export const closeEveryLibrary = () => set(false);
export function useEveryLibraryOpen(): boolean {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; }, () => open, () => false);
}
