import { useEffect, useSyncExternalStore } from "react";
import { ROOMS_FEATURE, type RoomsApi, type RoomState } from "../../../../crew-rooms.js";
import { crewFeature } from "../../view.js";

export const roomsApi = crewFeature<RoomsApi>(ROOMS_FEATURE);

/** Each channel's round state, shared by every rooms component and read synchronously by decorations. */
const states = new Map<string, RoomState | null>();
const loading = new Set<string>();
const listeners = new Set<() => void>();
let version = 0;
let listening = false;

function notify(): void { version += 1; for (const listener of listeners) listener(); }

/** Reads a channel's state again. A host without the rooms feature leaves it null. */
export function reload(channelId: string): void {
  if (loading.has(channelId)) return;
  loading.add(channelId);
  void roomsApi.state(channelId).then((state) => { states.set(channelId, state); }, () => { states.set(channelId, null); })
    .finally(() => { loading.delete(channelId); notify(); });
}

function listen(): void {
  if (listening || typeof window === "undefined" || !window.desktop?.onEvent) return;
  listening = true;
  window.desktop.onEvent((event) => {
    if (event.type === "crew-feature" && event.feature === ROOMS_FEATURE && event.name === "changed") {
      const id = (event.payload as { channelId?: unknown } | null)?.channelId;
      if (typeof id === "string") reload(id);
    }
    // A run starting or ending changes who answers now.
    if (event.type === "state") for (const id of states.keys()) reload(id);
  });
}

/** The state last read for a channel; starts a read the first time it is asked for. */
export function roomState(channelId: string | undefined): RoomState | null {
  if (!channelId) return null;
  listen();
  if (!states.has(channelId)) { states.set(channelId, null); reload(channelId); }
  return states.get(channelId) ?? null;
}

const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; };
/** A channel's round state, kept current from the host's "changed" events. */
export function useRoomState(channelId: string | undefined): RoomState | null {
  useSyncExternalStore(subscribe, () => version);
  useEffect(() => { if (channelId) reload(channelId); }, [channelId]);
  return roomState(channelId);
}
/** For tests. */
export function resetRoomStore(): void { states.clear(); loading.clear(); notify(); }
export function setRoomState(state: RoomState): void { states.set(state.channelId, state); notify(); }
