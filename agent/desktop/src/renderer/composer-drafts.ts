import { useReducer, useRef } from "react";
import type { ConversationTarget } from "../shared.js";

export const chatsDraft = { project: null };
const prefix = "exp-code:composer:v1:";

export function keyFor(target: ConversationTarget): string {
  if (typeof target === "string") return `thread:${target}`;
  return target.project === null ? "chats" : `project:${target.project}`;
}

/** New-chat drafts belong to the desktop profile. Follow-up edits stay in memory. */
export function useComposerDrafts() {
  const entries = useRef(new Map<string, { text: string }>());
  const [, render] = useReducer((version: number) => version + 1, 0);

  function read(target: ConversationTarget) {
    const key = keyFor(target);
    const cached = entries.current.get(key);
    if (cached) return cached;
    let text = "";
    if (typeof target !== "string") {
      try { text = window.localStorage.getItem(prefix + key) ?? ""; } catch { /* Storage can be unavailable. */ }
    }
    const entry = { text };
    entries.current.set(key, entry);
    return entry;
  }

  function write(target: ConversationTarget, text: string, persist = true) {
    const key = keyFor(target);
    const entry = { text };
    entries.current.set(key, entry);
    if (persist && typeof target !== "string") {
      try {
        if (text) window.localStorage.setItem(prefix + key, text);
        else window.localStorage.removeItem(prefix + key);
      } catch { /* Keep the in-memory draft if the profile's storage is full. */ }
    }
    render();
    return entry;
  }
  return { read, write };
}
