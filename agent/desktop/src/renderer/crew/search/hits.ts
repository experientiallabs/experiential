/** Message search in the window: pure helpers (tested without a window) and the debounced search hook. */
import { useCallback, useEffect, useRef, useState } from "react";
import type { CrewBot, CrewChannel, CrewRoster, CrewSearchHit, CrewSearchResult } from "../../../shared.js";
import type { CrewShell } from "../shell.js";
import type { CrewView } from "../slots/types.js";

/** Shorter queries search names only. */
export const MIN_QUERY = 2;

/** The shell actions search uses; the lead adds them to `CrewShell`. Optional until then. */
export type SearchShell = CrewShell & {
  /** Scrolls the open chat to a hit's turn and highlights it briefly. */
  reveal?(hit: CrewSearchHit): void;
};

export const searchable = (query: string) => query.trim().length >= MIN_QUERY;

/** The snippet in three parts: before, the match, after. An empty or invalid span marks nothing. */
export function snippetParts(hit: Pick<CrewSearchHit, "snippet" | "match">): [string, string, string] {
  const [start, end] = hit.match;
  const text = hit.snippet;
  if (!(start >= 0 && end > start && end <= text.length)) return [plainSnippet(text), "", ""];
  return [plainSnippet(text.slice(0, start)), text.slice(start, end), plainSnippet(text.slice(end))];
}

/**
 * A snippet's text as it reads, not as it was typed: Markdown marks (emphasis, code ticks, heading
 * hashes, table pipes and rule rows) go and spaces collapse. The match itself is left as found.
 */
export function plainSnippet(text: string): string {
  return text
    .replace(/\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?/g, " ")
    .replace(/\s*\|\s*/g, " ")
    .replace(/(\*\*|__|`+|~~)/g, "")
    .replace(/(^|\s)#{1,6}\s+/g, "$1")
    .replace(/\s+/g, " ");
}

/** Who a hit belongs to: the bot (any of its threads) or the channel; null when the chat is gone. */
export function hitOwner(hit: CrewSearchHit, roster: CrewRoster): { kind: "bot"; bot: CrewBot } | { kind: "channel"; channel: CrewChannel } | null {
  if (hit.chat?.kind === "bot") {
    const bot = roster.bots.find((entry) => entry.id === hit.chat!.id);
    return bot ? { kind: "bot", bot } : null;
  }
  if (hit.chat?.kind === "channel") {
    const channel = roster.channels.find((entry) => entry.id === hit.chat!.id);
    return channel ? { kind: "channel", channel } : null;
  }
  return null;
}

/** "{bot or channel} · {title}", or the name alone when the title is empty or repeats it. */
export function hitLabel(name: string, title: string): string {
  const clean = title.trim();
  return clean && clean !== name ? `${name} · ${clean}` : name;
}

/** Opens a hit's chat and lands on its message. */
export function openHit(hit: CrewSearchHit, view: CrewView, shell: SearchShell): void {
  if (hit.chat) view.select(hit.chat);
  shell.reveal?.(hit);
}

export interface MessageSearch {
  /** The latest answer for the current query; null before it arrives or for a short query. */
  result: CrewSearchResult | null;
  /** The query `result` answers. */
  answered: string;
  loading: boolean;
  failed: boolean;
  retry(): void;
}

/** Searches messages `delay` ms after the query stops changing; answers to older queries are dropped. */
export function useMessageSearch(query: string, options: { delay: number; limit: number; conversationId?: string }): MessageSearch {
  const { delay, limit, conversationId } = options;
  const [state, setState] = useState<Omit<MessageSearch, "retry">>({ result: null, answered: "", loading: false, failed: false });
  const [attempt, setAttempt] = useState(0);
  const latest = useRef(0);
  const trimmed = query.trim();
  useEffect(() => {
    const request = ++latest.current;
    if (trimmed.length < MIN_QUERY) { setState({ result: null, answered: "", loading: false, failed: false }); return; }
    setState((current) => ({ ...current, loading: true }));
    const timer = setTimeout(() => {
      window.desktop.crew.search(trimmed, { limit, ...(conversationId ? { conversationId } : {}) }).then(
        (result) => { if (request === latest.current) setState({ result, answered: trimmed, loading: false, failed: false }); },
        () => { if (request === latest.current) setState({ result: null, answered: trimmed, loading: false, failed: true }); });
    }, delay);
    return () => clearTimeout(timer);
  }, [trimmed, delay, limit, conversationId, attempt]);
  const retry = useCallback(() => setAttempt((count) => count + 1), []);
  return { ...state, retry };
}
