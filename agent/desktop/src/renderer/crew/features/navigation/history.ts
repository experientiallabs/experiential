import { useSyncExternalStore } from "react";
import type { CrewChat } from "../../../../shared.js";

/**
 * The window's view history for this session: the chats and Workspace pages the person opened, in
 * order, with Back and Forward (Mod+[ and Mod+]). Moving through it opens the entry again without
 * adding to it. A page is recorded when its frame mounts; it can be opened again only when it was
 * opened from somewhere that knows how (a Workspace entry or its Cmd+K command).
 */
export type HistoryEntry =
  | { kind: "chat"; chat: CrewChat | null }
  | { kind: "page"; id: string; reopen: (() => void) | null; close: (() => void) | null };

const LIMIT = 100;
let entries: HistoryEntry[] = [];
let index = -1;
/** Set while Back or Forward opens an entry, so what it opens is not recorded again. */
let moving: HistoryEntry | null = null;
let pendingReopen: { reopen: () => void; at: number } | null = null;
let version = 0;
const listeners = new Set<() => void>();
const changed = () => { version += 1; for (const listener of listeners) listener(); };

const sameChat = (a: CrewChat | null, b: CrewChat | null) => (a?.kind ?? "") === (b?.kind ?? "") && (a?.id ?? "") === (b?.id ?? "") && (a?.thread ?? "") === (b?.thread ?? "");
const same = (a: HistoryEntry | undefined, b: HistoryEntry) => !!a && a.kind === b.kind
  && (a.kind === "chat" ? sameChat(a.chat, (b as typeof a).chat) : a.id === (b as typeof a).id);

function push(entry: HistoryEntry) {
  if (same(entries[index], entry)) { if (entry.kind === "page") entries[index] = entry; changed(); return; }
  // The window's first moment, before its chats load, is no place to go back to.
  if (entries.length === 1 && entries[0]!.kind === "chat" && entries[0]!.chat === null) { entries = [entry]; index = 0; changed(); return; }
  entries = [...entries.slice(0, index + 1), entry].slice(-LIMIT);
  index = entries.length - 1;
  changed();
}

/** The open chat changed (null: Home). */
export function visitChat(chat: CrewChat | null): void {
  if (moving) { if (moving.kind === "chat" && sameChat(moving.chat, chat)) moving = null; return; }
  push({ kind: "chat", chat: chat ? { kind: chat.kind, id: chat.id, ...(chat.thread ? { thread: chat.thread } : {}) } : null });
}

/** What opens the next page again (a Workspace entry, its command); the next page frame to mount takes it. */
export function willOpenPage(reopen: () => void): void { pendingReopen = { reopen, at: Date.now() }; }

/** A page frame mounted; `close` leaves it. Returns what the frame calls when it unmounts. */
export function pageShown(id: string, close: () => void): () => void {
  const reopen = pendingReopen && Date.now() - pendingReopen.at < 2000 ? pendingReopen.reopen : null;
  pendingReopen = null;
  const current = entries[index];
  if (moving?.kind === "page" && moving.id === id && current?.kind === "page" && current.id === id) {
    moving = null;
    current.close = close;
  } else push({ kind: "page", id, reopen, close });
  const entry = entries[index];
  return () => { if (entry?.kind === "page" && entry.close === close) entry.close = null; };
}

/** Whether an entry can be opened again: a chat always, a page only with a way to reopen it. */
const usable = (entry: HistoryEntry) => entry.kind === "chat" || entry.reopen !== null;

function step(direction: -1 | 1, open: (chat: CrewChat | null) => void): boolean {
  let target = index + direction;
  while (target >= 0 && target < entries.length && !usable(entries[target]!)) target += direction;
  if (target < 0 || target >= entries.length) return false;
  const leaving = entries[index];
  const entry = entries[target]!;
  index = target;
  moving = entry;
  if (leaving?.kind === "page") leaving.close?.();
  if (entry.kind === "chat") open(entry.chat);
  else entry.reopen?.();
  // Opening the same chat again changes nothing to record; clear the mark after this turn either way.
  setTimeout(() => { if (moving === entry) moving = null; }, 0);
  changed();
  return true;
}
export const goBack = (open: (chat: CrewChat | null) => void) => step(-1, open);
export const goForward = (open: (chat: CrewChat | null) => void) => step(1, open);

function canStep(direction: -1 | 1): boolean {
  for (let target = index + direction; target >= 0 && target < entries.length; target += direction) if (usable(entries[target]!)) return true;
  return false;
}
export function useHistory(): { canBack: boolean; canForward: boolean } {
  useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => version, () => version);
  return { canBack: canStep(-1), canForward: canStep(1) };
}

/** Forgets everything (tests). */
export function resetHistory(): void { entries = []; index = -1; moving = null; pendingReopen = null; changed(); }
/** The entries and the current position (tests). */
export function historyNow(): { entries: readonly HistoryEntry[]; index: number } { return { entries, index }; }
