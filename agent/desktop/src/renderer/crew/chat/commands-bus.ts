import { useEffect, useRef, useSyncExternalStore } from "react";

/**
 * Requests the window header and menus make of the open chat. A "toast" goes to the window's one
 * toast stack (ui/Toast.tsx), not to a chat; one with a `key` replaces an earlier toast of that key,
 * and "dismiss-toast" removes it, leaving every other toast. `conversationId`, when set, names the
 * chat meant; a chat showing another conversation ignores the request.
 */
export type ChatRequest = ({ type: "find" | "close-find" | "start-fresh" | "compact" | "focus" }
  | { type: "reveal"; key: string }
  | { type: "toast"; text: string; undo?: () => void; key?: string; /** The remedy, as the toast's one button (Open Voice settings). */ action?: { label: string; run(): void } }
  | { type: "dismiss-toast"; key: string }) & { conversationId?: string };
type Listener = (request: ChatRequest) => void;
const listeners = new Set<Listener>();

export function requestChat(request: ChatRequest): void {
  for (const listener of listeners) listener(request);
}
export function useChatRequests(listener: Listener): void {
  const current = useRef(listener);
  current.current = listener;
  useEffect(() => {
    const call: Listener = (request) => current.current(request);
    listeners.add(call);
    return () => { listeners.delete(call); };
  }, []);
}

/** Each mounted chat's conversation and whether its find bar is open, for a header's find toggle. */
const finding = new Map<string, boolean>();
const findListeners = new Set<() => void>();
let findVersion = 0;
/** A chat reports its find bar; `null` when the chat leaves the window. */
export function reportFind(conversationId: string, open: boolean | null): void {
  if (open === null) finding.delete(conversationId); else finding.set(conversationId, open);
  findVersion += 1;
  for (const listener of findListeners) listener();
}
/** Whether a chat of this conversation is in the window (`shown`) and has its find bar open. */
export function useFindState(conversationId: string | null | undefined): { shown: boolean; open: boolean } {
  useSyncExternalStore((listener) => { findListeners.add(listener); return () => { findListeners.delete(listener); }; }, () => findVersion);
  return { shown: !!conversationId && finding.has(conversationId), open: !!conversationId && finding.get(conversationId) === true };
}

/** Reveals waiting for their chat to open: a message shown from elsewhere (a Library page's Show in chat). */
const pendingReveals = new Map<string, string>();
/** Flashes the message `key` of a conversation: now when that chat is in the window, else once it opens. */
export function revealWhenShown(conversationId: string, key: string): void {
  if (finding.has(conversationId)) requestChat({ type: "reveal", key, conversationId });
  else pendingReveals.set(conversationId, key);
}
/** The reveal waiting for this conversation, taken once. */
export function takePendingReveal(conversationId: string): string | null {
  const key = pendingReveals.get(conversationId) ?? null;
  pendingReveals.delete(conversationId);
  return key;
}
