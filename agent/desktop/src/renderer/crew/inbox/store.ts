import { useEffect, useMemo, useSyncExternalStore } from "react";
import type { CrewInboxItem, DesktopEvent } from "../../../shared.js";
import { useCrewView } from "../view.js";
import { approvalItems } from "./model.js";

/**
 * One copy of the saved inbox for the whole window (sidebar row, panel and home read it together).
 * The host announces changes with a `crew-inbox` event carrying the items; until it does, run ends,
 * questions and roster changes trigger a reread.
 */
let items: CrewInboxItem[] = [];
const listeners = new Set<() => void>();
let started = false;
let timer: ReturnType<typeof setTimeout> | null = null;

function set(next: CrewInboxItem[]): void {
  items = next;
  for (const listener of listeners) listener();
}
async function reload(): Promise<void> {
  try { set(await window.desktop.crew.inbox()); } catch { /* The host has no inbox yet: keep what is shown. */ }
}
function reloadSoon(): void {
  if (timer) clearTimeout(timer);
  timer = setTimeout(() => { timer = null; void reload(); }, 150);
}
function start(): void {
  if (started) return;
  started = true;
  void reload();
  window.desktop.onEvent((event: DesktopEvent) => {
    const loose = event as { type: string; items?: unknown };
    if (loose.type === "crew-inbox" && Array.isArray(loose.items)) set(loose.items as CrewInboxItem[]);
    else if (event.type === "crew-roster") reloadSoon();
    else if (event.type === "events" && event.events.some((entry) => entry.type === "run_end" || entry.type === "question" || entry.type === "run_start")) reloadSoon();
  });
}
function subscribe(listener: () => void): () => void {
  start();
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Changes shown at once, then saved by the host; a failed save rereads the inbox. */
export const inboxActions = {
  read(id: string, read: boolean) {
    if (id.startsWith("approval:")) return;
    set(items.map((item) => item.id === id ? { ...item, read } : item));
    window.desktop.crew.inboxRead(id, read).catch(reload);
  },
  readAll() {
    set(items.map((item) => ({ ...item, read: true })));
    window.desktop.crew.inboxReadAll().catch(reload);
  },
  done(id: string) {
    if (id.startsWith("approval:")) return;
    set(items.map((item) => item.id === id ? { ...item, done: true, read: true } : item));
    window.desktop.crew.inboxDone(id).catch(reload);
  },
};

/** The saved inbox plus the live tool approvals, newest first. */
export function useInbox(): CrewInboxItem[] {
  const view = useCrewView();
  const saved = useSyncExternalStore(subscribe, () => items, () => items);
  useEffect(() => { start(); }, []);
  return useMemo(() => [...approvalItems(view.reviews, view.roster), ...saved].sort((a, b) => b.at - a.at), [saved, view.reviews, view.roster]);
}
