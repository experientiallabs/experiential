import { useEffect, useRef, useState, type RefObject } from "react";
import { ChevronDown, ChevronUp, X } from "lucide-react";
import type { FindHit } from "../../../crew-chat-types.js";
import { chatApi } from "./useConversation.js";

/** Text ranges of `query` inside `root`, in reading order, case-insensitively. */
export function findRanges(root: Node, query: string): Range[] {
  const needle = query.toLocaleLowerCase();
  if (!needle) return [];
  const ranges: Range[] = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (node) => (node.parentElement?.closest("[data-message]") && !node.parentElement.closest("button, [aria-hidden=true]")) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT,
  });
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const text = (node.textContent ?? "").toLocaleLowerCase();
    for (let index = text.indexOf(needle); index >= 0; index = text.indexOf(needle, index + needle.length)) {
      const range = document.createRange();
      range.setStart(node, index);
      range.setEnd(node, index + needle.length);
      ranges.push(range);
    }
  }
  return ranges;
}

type Highlights = { set(name: string, value: unknown): void; delete(name: string): void };
const highlights = () => (globalThis.CSS as unknown as { highlights?: Highlights }).highlights;
const HighlightClass = (globalThis as unknown as { Highlight?: new (...ranges: Range[]) => unknown }).Highlight;

/**
 * Find in this conversation (⌘F): highlights every hit on screen, Enter and Shift+Enter move between
 * them, and hits on other versions of a message are listed below, a click away.
 */
export function FindBar({ conversationId, root, close, onSearch, openBranch }: {
  conversationId: string;
  root: RefObject<HTMLElement | null>;
  close(): void;
  /** Tells the transcript to draw every message while searching. */
  onSearch(active: boolean): void;
  openBranch(runId: string): void;
}) {
  const [query, setQuery] = useState("");
  const [ranges, setRanges] = useState<Range[]>([]);
  const [current, setCurrent] = useState(0);
  const [offBranch, setOffBranch] = useState<FindHit[]>([]);
  const field = useRef<HTMLInputElement>(null);
  useEffect(() => { field.current?.focus(); field.current?.select(); }, []);
  useEffect(() => () => { highlights()?.delete("crew-find"); highlights()?.delete("crew-find-current"); onSearch(false); }, [onSearch]);

  // Debounced: the host searches every branch; the screen is searched for highlights.
  useEffect(() => {
    onSearch(!!query.trim());
    const timer = setTimeout(() => {
      const next = root.current ? findRanges(root.current, query.trim()) : [];
      setRanges(next);
      setCurrent(next.length ? next.length - 1 : 0);
      if (!query.trim()) { setOffBranch([]); return; }
      void chatApi.find(conversationId, query.trim()).then((hits) => setOffBranch(hits.filter((hit) => hit.offBranch)), () => setOffBranch([]));
    }, 180);
    return () => clearTimeout(timer);
  }, [query, conversationId, root, onSearch]);

  useEffect(() => {
    const store = highlights();
    if (!store || !HighlightClass) return;
    store.set("crew-find", new HighlightClass(...ranges));
    const active = ranges[current];
    if (active) {
      store.set("crew-find-current", new HighlightClass(active));
      active.startContainer.parentElement?.scrollIntoView({ block: "center" });
    } else store.delete("crew-find-current");
  }, [ranges, current]);

  const step = (delta: number) => { if (ranges.length) setCurrent((index) => (index + delta + ranges.length) % ranges.length); };
  const count = query.trim() ? (ranges.length ? `${current + 1} of ${ranges.length}` : "No results") : "";
  return <div>
    <div className="crew-find" role="search" aria-label="Find in this conversation">
      <input ref={field} value={query} aria-label="Find in this conversation" placeholder="Find in this conversation"
        onChange={(event) => setQuery(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") { event.preventDefault(); step(event.shiftKey ? -1 : 1); }
          else if (event.key === "Escape") { event.preventDefault(); close(); }
        }} />
      <span className="crew-find-count" role="status">{count}</span>
      <button type="button" aria-label="Previous result" disabled={!ranges.length} onClick={() => step(-1)}><ChevronUp size={15} /></button>
      <button type="button" aria-label="Next result" disabled={!ranges.length} onClick={() => step(1)}><ChevronDown size={15} /></button>
      <button type="button" aria-label="Close find" onClick={close}><X size={15} /></button>
    </div>
    {offBranch.length > 0 && <div className="crew-find-results" aria-label="Results in other versions">
      <p className="px-3 py-1 text-[12px] text-muted">In other versions</p>
      {offBranch.slice(0, 20).map((hit, index) => <button key={`${hit.runId}-${hit.side}-${index}`} type="button" onClick={() => openBranch(hit.runId)}>
        {hit.snippet.slice(0, hit.start)}<mark className="crew-hit">{hit.snippet.slice(hit.start, hit.end)}</mark>{hit.snippet.slice(hit.end)}
      </button>)}
    </div>}
  </div>;
}
