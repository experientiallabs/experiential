import { useSyncExternalStore } from "react";
import { defineSlot } from "./registry.js";
import type { SidePane } from "./types.js";

/** Panes beside the chat column (a file of the team, a picture), one open per conversation. */
export const sidePanes = defineSlot<SidePane>("side pane");

/** The pane open beside one conversation; `nonce` changes on every open, even of the same pane. */
export interface OpenSidePane { id: string; payload: unknown; nonce: number }

// Remembered per conversation, so coming back to a chat shows the pane it had.
const open = new Map<string, OpenSidePane>();
// What had focus when a pane opened: closing hands focus back to it.
const openers = new Map<string, Element | null>();
const listeners = new Set<() => void>();
let version = 0;
let nonce = 0;
const notify = () => { version += 1; for (const listener of listeners) listener(); };

/**
 * Opens a registered pane beside a conversation's chat (replacing the one it had). `payload` is
 * what the pane draws: a path, a picture, anything the feature passes.
 */
export function openSidePane(conversationId: string, id: string, payload?: unknown): void {
  if (!sidePanes.entries().some((entry) => entry.id === id)) throw new Error(`No side pane "${id}" is registered.`);
  if (!open.has(conversationId)) openers.set(conversationId, typeof document === "undefined" ? null : document.activeElement);
  open.set(conversationId, { id, payload, nonce: ++nonce });
  notify();
}

/** Closes the pane beside a conversation (with `id`, only when that pane is the open one) and gives focus back to its opener. */
export function closeSidePane(conversationId: string, id?: string): void {
  const current = open.get(conversationId);
  if (!current || (id && current.id !== id)) return;
  open.delete(conversationId);
  const opener = openers.get(conversationId);
  openers.delete(conversationId);
  notify();
  if (typeof HTMLElement !== "undefined" && opener instanceof HTMLElement && document.contains(opener)) requestAnimationFrame(() => opener.focus({ preventScroll: true }));
}

/** The pane open beside `conversationId`, or null. */
export function sidePaneOf(conversationId: string | null): OpenSidePane | null {
  return conversationId ? open.get(conversationId) ?? null : null;
}

/** For the chat: re-renders when a pane opens or closes anywhere. */
export function useSidePane(conversationId: string | null): OpenSidePane | null {
  useSyncExternalStore((listener) => { listeners.add(listener); return () => { listeners.delete(listener); }; }, () => version, () => version);
  return sidePaneOf(conversationId);
}
