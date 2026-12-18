import { useSyncExternalStore } from "react";

/** Whether a channel opens as its feed of threads, remembered on this device. */
const listeners = new Set<() => void>();
const memory = new Map<string, boolean>();
const storageKey = (channelId: string) => `crew:rooms:feed:${channelId}`;

export function feedOn(channelId: string): boolean {
  if (memory.has(channelId)) return memory.get(channelId)!;
  let on = false;
  try { on = window.localStorage.getItem(storageKey(channelId)) === "1"; } catch { /* Storage may be unavailable. */ }
  memory.set(channelId, on);
  return on;
}
export function setFeed(channelId: string, on: boolean): void {
  memory.set(channelId, on);
  try { if (on) window.localStorage.setItem(storageKey(channelId), "1"); else window.localStorage.removeItem(storageKey(channelId)); } catch { /* Kept for this session only. */ }
  for (const listener of listeners) listener();
}
const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; };
export function useFeed(channelId: string | undefined): boolean {
  return useSyncExternalStore(subscribe, () => channelId ? feedOn(channelId) : false);
}
