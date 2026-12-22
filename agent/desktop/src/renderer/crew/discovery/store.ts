import { useEffect, useSyncExternalStore } from "react";
import type { DesktopEvent } from "../../../shared.js";
import type { DiscoveryApi, DiscoveryView, FeatureId, NextId, NudgeId } from "../../../main/crew-features/discovery.js";
import { crewFeature } from "../view.js";

export type { FeatureId, NextId, NudgeId, DiscoveryView };

/**
 * The window's copy of what the person has reached (main/crew-features/discovery.ts). Surfaces ask
 * `useExposed(id)`; nothing is hidden until the host answered, then only what was not reached yet.
 */
export const discoveryApi = crewFeature<DiscoveryApi>("discovery");

let state: DiscoveryView | null = null;
let started = false;
const listeners = new Set<() => void>();
function set(next: DiscoveryView): void { state = next; for (const listener of listeners) listener(); }
/** Starts reading the state (the first subscriber does; tests call it directly). */
export function start(): void {
  if (started || typeof window === "undefined" || !window.desktop?.crew) return;
  started = true;
  window.desktop.onEvent((event: DesktopEvent) => {
    if (event.type === "crew-feature" && event.feature === "discovery" && event.name === "changed" && event.payload) set(event.payload as DiscoveryView);
    // Not read yet (the host was not ready, and a page may hold the window's timers): any event from the host asks again.
    else if (!state && !loading) load(0);
  });
  load(0);
}
/** Reads the state, again a little later if the host was not ready (its features load after the window): never left unread. */
let loading = false;
function load(attempt: number): void {
  loading = true;
  void discoveryApi.state().then((next) => { loading = false; set(next); },
    () => { loading = false; if (attempt < 40) setTimeout(() => { if (!state) load(attempt + 1); }, Math.min(2_000, 100 * 2 ** attempt)); });
}
function subscribe(listener: () => void): () => void { start(); listeners.add(listener); return () => { listeners.delete(listener); }; }

/** The state, or null until the host answered. */
export function useDiscovery(): DiscoveryView | null {
  return useSyncExternalStore(subscribe, () => state, () => state);
}
export function discoveryNow(): DiscoveryView | null { return state; }

/** Whether a surface shows: everything under Show all features, else once it was reached. */
export function exposed(view: DiscoveryView | null, id: FeatureId): boolean {
  return !!view && (view.showAll || !!view.unlocked[id]);
}
export function useExposed(id: FeatureId): boolean { return exposed(useDiscovery(), id); }

/** The person reached a surface another way (Cmd+K, search, a link): it stays from now on. */
export function unlock(id: FeatureId): void {
  if (state && (state.showAll || state.unlocked[id])) return;
  void discoveryApi.unlock(id).then(set, () => {});
}
export function setShowAll(on: boolean): Promise<void> { return discoveryApi.setShowAll(on).then(set); }
export function markNudge(id: NudgeId, mark: "shown" | "closed" | "acted"): void { void discoveryApi.nudge(id, mark).then(set, () => {}); }
export function dismissNext(id: NextId): void { void discoveryApi.dismissNext(id).then(set, () => {}); }
export function resetTips(): Promise<void> { return discoveryApi.resetTips().then(set); }

/** Re-reads the state when the roster's size changes (a second bot opens channels). */
export function useRosterUnlocks(bots: number, channels: number): void {
  useEffect(() => { if (started) void discoveryApi.state().then(set, () => {}); }, [bots, channels]);
}

/** For tests. */
export function setDiscoveryForTests(next: DiscoveryView | null): void { state = next; started = next !== null; for (const listener of listeners) listener(); }
