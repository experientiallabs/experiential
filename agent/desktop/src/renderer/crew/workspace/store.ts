import { useSyncExternalStore } from "react";
import type { CrewChat } from "../../../shared.js";

/** Whether the Workspace page is open. One small store, like the other pages'. */
let open = false;
const listeners = new Set<() => void>();
function set(next: boolean) { if (next === open) return; open = next; for (const listener of listeners) listener(); }
export const openWorkspace = () => { setWork(null); set(true); };
export const closeWorkspace = () => set(false);
export function useWorkspaceOpen(): boolean {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => open, () => open);
}

/** The work view open over the chat area: a bot's or channel's page of a work feature (Data, Pages, ...). */
export interface OpenWork { id: string; chat: CrewChat }
let work: OpenWork | null = null;
const workListeners = new Set<() => void>();
function setWork(next: OpenWork | null) { if (next === work) return; work = next; for (const listener of workListeners) listener(); }
export const openWorkView = (id: string, chat: CrewChat) => { set(false); setWork({ id, chat: { kind: chat.kind, id: chat.id } }); };
export const closeWorkView = () => setWork(null);
export function useWorkView(): OpenWork | null {
  return useSyncExternalStore((listener) => { workListeners.add(listener); return () => workListeners.delete(listener); }, () => work, () => work);
}
