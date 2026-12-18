import { useEffect, useSyncExternalStore } from "react";
import type { BoardApi } from "../../../../main/crew-features/board.js";
import type { BoardCard, BoardStatus } from "../../../../main/crew-features/board-model.js";
import type { Problem } from "../../../../main/crew-features/board-problems.js";
import type { BoardSettings } from "../../../../main/crew-features/board-store.js";
import { crewFeature } from "../../view.js";
import { currentLocale, t } from "../../locales/use-locale.js";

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

/**
 * A value the host keeps: read once, then replaced by each of the host's `event` frames. Null
 * until the first read.
 */
function live<T>(event: string, read: () => Promise<T>, fromPayload: (payload: unknown) => T, empty: T) {
  const value = store<T | null>(null);
  let watching = false;
  const watch = () => {
    if (watching) return;
    watching = true;
    window.desktop.onEvent((frame) => {
      if (frame.type === "crew-feature" && frame.feature === "board" && frame.name === event) value.set(fromPayload(frame.payload));
    });
    void read().then((next) => { if (value.get() === null) value.set(next); }, () => value.set(empty));
  };
  return () => {
    useEffect(watch, []);
    return useSyncExternalStore(value.subscribe, value.get);
  };
}

/** The board's cards, live. */
export const useBoardCards = live<BoardCard[]>("changed", () => boardApi.list(), (payload) => (payload as { cards: BoardCard[] }).cards, []);
/** The problems, live (open ones first, as the host keeps them). */
export const useProblems = live<Problem[]>("problems", () => boardApi.problems(), (payload) => (payload as { problems: Problem[] }).problems, []);
/** The board's settings, live. */
export const useBoardSettings = live<BoardSettings>("settings", () => boardApi.settings(), (payload) => payload as BoardSettings, { autoDispatch: true, reportTo: null, lastSeenAt: 0, dispatchPause: null });

/** Which page is open over the chat area, and the card (or filter) the board opens on. */
export interface BoardOpen { open: "board" | "problems" | null; cardId?: string; ownerId?: string; channelId?: string; nonce?: number }
const page = store<BoardOpen>({ open: null });
let opened = 0;
/** Opens the board (again, fresh) on a card or a filter. */
export const openBoard = (at: Omit<BoardOpen, "open" | "nonce"> = {}) => page.set({ open: "board", ...at, nonce: opened += 1 });
export const openProblems = () => page.set({ open: "problems", nonce: opened += 1 });
export const closeBoard = () => page.set({ open: null });
export const useBoardPage = () => useSyncExternalStore(page.subscribe, page.get);

/** A card by the short id tools print (`[1a2b3c4d]`), when it is still on the board. */
export function cardByShortId(list: readonly BoardCard[] | null, output: string): BoardCard | undefined {
  const id = /\[([0-9a-f]{8})\]/.exec(output)?.[1];
  return id ? list?.find((card) => card.id.startsWith(id)) : undefined;
}

/** A column's name in the window's language. */
export const statusLabel = (status: BoardStatus) => t(`teams.board.status.${status}`);

/** "Dec 18", or "Dec 18, 2027" in another year. */
export function shortDate(at: number): string {
  const date = new Date(at);
  return date.toLocaleDateString(currentLocale(), { month: "short", day: "numeric", ...(date.getFullYear() !== new Date().getFullYear() ? { year: "numeric" } : {}) });
}
