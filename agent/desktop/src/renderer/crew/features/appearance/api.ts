import { useSyncExternalStore } from "react";
import type { AppearanceApi, AppearanceStatus } from "../../../../main/crew-features/appearance/index.js";
import { crewFeature } from "../../view.js";
import { applyAppearance, cacheAppearance } from "./apply.js";

export const appearance = crewFeature<AppearanceApi>("appearance");

let status: AppearanceStatus | null = null;
const listeners = new Set<() => void>();

/** Applies and caches a status the host returned, and tells every reader. */
export function accept(next: AppearanceStatus | null): AppearanceStatus | null {
  if (!next) return status;
  status = next;
  applyAppearance({ ...next, topBar: next.platform === "darwin" && next.frameInUse === "compact" });
  cacheAppearance(next);
  for (const listener of listeners) listener();
  return next;
}
/** Reads the host's status once (the bridge calls this when the window opens). */
export function load(): Promise<void> {
  return appearance.status().then((next) => { accept(next); }, () => {});
}
/** The host's appearance status; null until it answered. */
export function useAppearance(): AppearanceStatus | null {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => status);
}
