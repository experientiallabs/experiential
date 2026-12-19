import { useSyncExternalStore } from "react";
import type { PluginReview, PluginTarget } from "../../../../main/crew-features/plugins.js";

/**
 * What the plugins feature shows: the Plugins page (`list`), and over it one plugin's inspector or a
 * review before adding (short dialogs, which also open alone from Settings).
 */
export type PluginsScreen =
  | { kind: "list" }
  | { kind: "inspect"; id: string }
  | { kind: "review"; token: string; review: PluginReview; target: PluginTarget };

let state: { page: boolean; dialog: Exclude<PluginsScreen, { kind: "list" }> | null } = { page: false, dialog: null };
const listeners = new Set<() => void>();
function set(next: typeof state) { state = next; for (const listener of listeners) listener(); }

/** `list` opens the page (and closes a dialog over it); a dialog opens over whatever is there; null closes both. */
export function openPlugins(screen: PluginsScreen | null): void {
  if (!screen) set({ page: false, dialog: null });
  else if (screen.kind === "list") set({ page: true, dialog: null });
  else set({ ...state, dialog: screen });
}
/** Closes the inspector or review and leaves the page as it was. */
export function closePluginDialog(): void { set({ ...state, dialog: null }); }

export function usePluginsScreen(): typeof state {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => state);
}
