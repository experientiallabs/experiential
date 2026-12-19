import { createPortal } from "react-dom";
import { useEffect, useRef, useState, type RefObject } from "react";
import { ChevronDown, ChevronUp, X } from "lucide-react";
import type { FindHit } from "../../../crew-chat-types.js";
import { chatApi } from "./useConversation.js";
import { IconButton } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";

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
/** Where the find field sits: a slot in the window header's right cluster (CrewApp renders it). */
export const FIND_SLOT_ID = "crew-header-find";

/**
 * Find in this chat: a right-aligned field in the header row (never an overlay on the transcript),
 * other versions' hits in a list under it.
 */
export function FindBar({ conversationId, root, close, onSearch, openBranch }: {
  conversationId: string;
  root: RefObject<HTMLElement | null>;
  close(): void;
  /** Tells the transcript to draw every message while searching. */
  onSearch(active: boolean): void;
  openBranch(runId: string): void;
}) {
  const t = useT();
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
  const count = query.trim() ? (ranges.length ? t("chatui.find.count", { current: current + 1, total: ranges.length }) : t("chatui.find.none")) : "";
  // The window's own chat docks find in the header; a chat inside a panel (a channel's thread) keeps it in the panel.
  const slot = typeof document === "undefined" || root.current?.closest('section[aria-label], [role="region"]') ? null : document.getElementById(FIND_SLOT_ID);
  const bar = <div className="crew-find-wrap">
    <div className="crew-find" role="search" aria-label={t("chatui.find.label")}>
      <input ref={field} value={query} aria-label={t("chatui.find.label")} placeholder={t("chatui.find.label")}
        onChange={(event) => setQuery(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") { event.preventDefault(); step(event.shiftKey ? -1 : 1); }
          else if (event.key === "Escape") { event.preventDefault(); close(); }
        }} />
      <span className="crew-find-count" role="status">{count}</span>
      <IconButton label={t("chatui.find.previous")} disabled={!ranges.length} onClick={() => step(-1)} icon={<ChevronUp size={15} />} />
      <IconButton label={t("chatui.find.next")} disabled={!ranges.length} onClick={() => step(1)} icon={<ChevronDown size={15} />} />
      <IconButton label={t("chatui.find.close")} onClick={close} icon={<X size={15} />} />
    </div>
    {offBranch.length > 0 && <div className="crew-find-results" aria-label={t("chatui.find.otherResults")}>
      <p className="px-3 py-1 text-[12px] text-muted">{t("chatui.find.otherVersions")}</p>
      {offBranch.slice(0, 20).map((hit, index) => <button key={`${hit.runId}-${hit.side}-${index}`} type="button" onClick={() => openBranch(hit.runId)}>
        {hit.snippet.slice(0, hit.start)}<mark className="crew-hit">{hit.snippet.slice(hit.start, hit.end)}</mark>{hit.snippet.slice(hit.end)}
      </button>)}
    </div>}
  </div>;
  return slot ? createPortal(bar, slot) : bar;
}
