import { useSyncExternalStore } from "react";

/** Whether the Workspace page is open. One small store, like the other pages'. */
let open = false;
const listeners = new Set<() => void>();
function set(next: boolean) { if (next === open) return; open = next; for (const listener of listeners) listener(); }
export const openWorkspace = () => set(true);
export const closeWorkspace = () => set(false);
export function useWorkspaceOpen(): boolean {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => open, () => open);
}
