import { useEffect, useRef } from "react";

/** Requests the window header and menus make of the open chat. */
export type ChatRequest =
  | { type: "find" | "start-fresh" | "compact" | "focus" }
  | { type: "reveal"; key: string }
  | { type: "toast"; text: string; undo?: () => void };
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
