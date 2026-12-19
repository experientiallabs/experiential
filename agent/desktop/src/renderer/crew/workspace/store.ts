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

/** When a Workspace entry last opened its page, so the page's Back returns to the Workspace. */
let enteredAt = 0;
export const markFromWorkspace = () => { enteredAt = Date.now(); };
export const cameFromWorkspace = () => Date.now() - enteredAt < 1500;

/** How many Workspace pages are open, so the sidebar keeps its Workspace row selected under one. */
let pages = 0;
const pageListeners = new Set<() => void>();
export function pageMounted(): () => void {
  pages += 1; for (const listener of pageListeners) listener();
  return () => { pages -= 1; for (const listener of pageListeners) listener(); };
}
export function useWorkspacePageOpen(): boolean {
  return useSyncExternalStore((listener) => { pageListeners.add(listener); return () => pageListeners.delete(listener); }, () => pages > 0, () => pages > 0);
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
