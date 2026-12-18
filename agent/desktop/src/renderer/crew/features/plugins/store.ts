import { useSyncExternalStore } from "react";
import type { PluginReview, PluginTarget } from "../../../../main/crew-features/plugins.js";

/** The plugins screen on top of the window: the list, one plugin's inspector, or a review before adding. */
export type PluginsScreen =
  | { kind: "list" }
  | { kind: "inspect"; id: string }
  | { kind: "review"; token: string; review: PluginReview; target: PluginTarget };

let current: PluginsScreen | null = null;
const listeners = new Set<() => void>();

export function openPlugins(screen: PluginsScreen | null): void {
  current = screen;
  for (const listener of listeners) listener();
}

export function usePluginsScreen(): PluginsScreen | null {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => current);
}

export const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;
