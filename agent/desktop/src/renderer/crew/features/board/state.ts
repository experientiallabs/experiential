import { useEffect, useSyncExternalStore } from "react";
import type { BoardApi } from "../../../../main/crew-features/board.js";
import type { BoardCard } from "../../../../main/crew-features/board-model.js";
import { crewFeature } from "../../view.js";

export const boardApi = crewFeature<BoardApi>("board");
/** Errors from the host arrive wrapped by Electron's invoke; show only the message, without the code. */
export const problemText = (error: unknown) => (error as Error).message
  .replace(/^Error invoking remote method '[^']+': (Error: )?/, "").replace(/^board_[a-z_]+: /, "");

type Listener = () => void;
function store<T>(initial: T) {
  let value = initial;
  const listeners = new Set<Listener>();
  return {
    get: () => value,
    set(next: T) { value = next; for (const listener of listeners) listener(); },
    subscribe(listener: Listener) { listeners.add(listener); return () => { listeners.delete(listener); }; },
  };
}

/** Every card, kept current by the host's "changed" events. Null until the first read. */
const cards = store<BoardCard[] | null>(null);
let watching = false;
function watch(): void {
  if (watching) return;
  watching = true;
  window.desktop.onEvent((event) => {
    if (event.type === "crew-feature" && event.feature === "board" && event.name === "changed") cards.set((event.payload as { cards: BoardCard[] }).cards);
  });
  void boardApi.list().then((list) => { if (cards.get() === null) cards.set(list); }, () => cards.set([]));
}
/** The board's cards, live. */
export function useBoardCards(): BoardCard[] | null {
  useEffect(watch, []);
  return useSyncExternalStore(cards.subscribe, cards.get);
}

/** Whether the Board page is open, and the card (or filter) it opens on. */
export interface BoardOpen { open: boolean; cardId?: string; ownerId?: string; channelId?: string; nonce?: number }
const page = store<BoardOpen>({ open: false });
let opened = 0;
/** Opens the page (again, fresh) on a card or a filter. */
export const openBoard = (at: Omit<BoardOpen, "open" | "nonce"> = {}) => page.set({ open: true, ...at, nonce: opened += 1 });
export const closeBoard = () => page.set({ open: false });
export const useBoardPage = () => useSyncExternalStore(page.subscribe, page.get);

/** A card by the short id tools print (`[1a2b3c4d]`), when it is still on the board. */
export function cardByShortId(list: readonly BoardCard[] | null, output: string): BoardCard | undefined {
  const id = /\[([0-9a-f]{8})\]/.exec(output)?.[1];
  return id ? list?.find((card) => card.id.startsWith(id)) : undefined;
}
