import { useEffect, useSyncExternalStore } from "react";
import { ROOMS_FEATURE, type RoomsApi, type RoomState, type ThreadSummary } from "../../../../crew-rooms.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";

export const roomsApi = crewFeature<RoomsApi>(ROOMS_FEATURE);

/**
 * Each channel thread's round state and each channel's thread list, shared by every rooms component
 * and read synchronously by decorations. A thread's state is keyed `<channel>:<conversation>`.
 */
const states = new Map<string, RoomState | null>();
const threadLists = new Map<string, ThreadSummary[] | "failed" | null>();
const loading = new Set<string>();
/** Reads asked for while the same read was in flight: they run again when it ends, so no change is missed. */
const again = new Set<string>();
const listeners = new Set<() => void>();
let version = 0;
let listening = false;

function notify(): void { version += 1; for (const listener of listeners) listener(); }
const key = (channelId: string, conversationId: string | undefined) => `${channelId}:${conversationId ?? ""}`;

/** The open channel's thread: the selected one, or the channel's own conversation. */
export function openThread(view: Pick<CrewView, "selected" | "channel">): string | undefined {
  return view.channel ? view.selected?.thread ?? view.channel.conversationId : undefined;
}

/** Reads a thread's state again. A host without the rooms feature leaves it null. */
export function reload(channelId: string, conversationId?: string): void {
  const id = key(channelId, conversationId);
  if (loading.has(id)) { again.add(id); return; }
  loading.add(id);
  void roomsApi.state(channelId, conversationId).then((state) => { states.set(id, state); }, () => { states.set(id, null); })
    .finally(() => { loading.delete(id); notify(); if (again.delete(id)) reload(channelId, conversationId); });
}
/** Reads a channel's threads again. */
export function reloadThreads(channelId: string): void {
  const id = `threads:${channelId}`;
  if (loading.has(id)) { again.add(id); return; }
  loading.add(id);
  void roomsApi.threads(channelId).then((list) => { threadLists.set(channelId, list); }, () => { threadLists.set(channelId, "failed"); })
    .finally(() => { loading.delete(id); notify(); if (again.delete(id)) reloadThreads(channelId); });
}
/** Every thread state and thread list of a channel, read again. */
export function reloadChannel(channelId: string): void {
  for (const id of states.keys()) {
    const [channel, conversation] = id.split(":");
    if (channel === channelId) reload(channelId, conversation || undefined);
  }
  if (threadLists.has(channelId)) reloadThreads(channelId);
}

function listen(): void {
  if (listening || typeof window === "undefined" || !window.desktop?.onEvent) return;
  listening = true;
  window.desktop.onEvent((event) => {
    if (event.type === "crew-feature" && event.feature === ROOMS_FEATURE && event.name === "changed") {
      const id = (event.payload as { channelId?: unknown } | null)?.channelId;
      if (typeof id === "string") reloadChannel(id);
    }
    // A run starting or ending changes who answers now, and which threads are working or unread.
    if (event.type === "state") {
      for (const id of states.keys()) { const [channel, conversation] = id.split(":"); reload(channel!, conversation || undefined); }
      for (const id of threadLists.keys()) reloadThreads(id);
    }
  });
}

/** The state last read for a thread; starts a read the first time it is asked for. */
export function roomState(channelId: string | undefined, conversationId?: string): RoomState | null {
  if (!channelId) return null;
  listen();
  const id = key(channelId, conversationId);
  if (!states.has(id)) { states.set(id, null); reload(channelId, conversationId); }
  return states.get(id) ?? null;
}
/** The open thread's state of the open channel. */
export const viewRoom = (view: Pick<CrewView, "selected" | "channel">) => roomState(view.channel?.id, openThread(view));

const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; };
/** A thread's round state, kept current from the host's "changed" events. */
export function useRoomState(channelId: string | undefined, conversationId?: string): RoomState | null {
  useSyncExternalStore(subscribe, () => version);
  useEffect(() => { if (channelId) reload(channelId, conversationId); }, [channelId, conversationId]);
  return roomState(channelId, conversationId);
}
/** A channel's threads: null while loading, "failed" when the read failed. */
export function useThreads(channelId: string | undefined): ThreadSummary[] | "failed" | null {
  useSyncExternalStore(subscribe, () => version);
  useEffect(() => { if (channelId) { listen(); reloadThreads(channelId); } }, [channelId]);
  return channelId ? threadLists.get(channelId) ?? null : null;
}
/** For tests. */
export function resetRoomStore(): void { states.clear(); threadLists.clear(); loading.clear(); again.clear(); notify(); }
export function setRoomState(state: RoomState): void { states.set(key(state.channelId, state.conversationId), state); notify(); }
