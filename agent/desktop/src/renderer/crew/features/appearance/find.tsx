import { ChevronDown, ChevronUp, X } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useT } from "../../locales/use-locale.js";

const ALL = "crew-find";
const CURRENT = "crew-find-current";

/** The open conversation's transcript: the element that holds its turns. */
export function transcriptRoot(): HTMLElement | null {
  return document.querySelector<HTMLElement>("[data-testid=\"turn\"]")?.parentElement ?? null;
}

/**
 * Every visible match of `query` in `root`, case-insensitive, in reading order. Text in form fields
 * and in folded or hidden parts is skipped, so a result is always something the person can see.
 */
export function findRanges(root: Node, query: string): Range[] {
  const needle = query.toLocaleLowerCase();
  if (!needle.trim()) return [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (node) => {
      const parent = node.parentElement;
      if (!parent || parent.closest("input, textarea, [contenteditable=\"true\"], [data-crew-find]")) return NodeFilter.FILTER_REJECT;
      return parent.checkVisibility() ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
    },
  });
  const ranges: Range[] = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const haystack = (node.textContent ?? "").toLocaleLowerCase();
    for (let at = haystack.indexOf(needle); at !== -1; at = haystack.indexOf(needle, at + needle.length)) {
      const range = document.createRange();
      range.setStart(node, at);
      range.setEnd(node, at + needle.length);
      ranges.push(range);
    }
  }
  return ranges;
}

function paint(ranges: Range[], current: number): void {
  CSS.highlights.set(ALL, new Highlight(...ranges));
  const active = ranges[current];
  if (active) {
    CSS.highlights.set(CURRENT, new Highlight(active));
    active.startContainer.parentElement?.scrollIntoView({ block: "center", behavior: "instant" });
  } else CSS.highlights.delete(CURRENT);
}
function clear(): void { CSS.highlights.delete(ALL); CSS.highlights.delete(CURRENT); }

/** A small bar over the conversation: Enter and Shift+Enter step through results, Escape closes. */
export function FindBar({ close }: { close: () => void }) {
  const t = useT();
  const input = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState("");
  const [result, setResult] = useState<{ ranges: Range[]; current: number }>({ ranges: [], current: 0 });
  const [place, setPlace] = useState<{ top: number; right: number } | null>(null);
  useEffect(() => { input.current?.focus(); input.current?.select(); return clear; }, []);
  // Sits at the top right of the conversation's column, clear of the side panels.
  useLayoutEffect(() => {
    const measure = () => {
      const column = transcriptRoot()?.parentElement?.getBoundingClientRect();
      setPlace(column ? { top: column.top + 8, right: window.innerWidth - column.right + 16 } : null);
    };
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, []);
  useEffect(() => {
    const root = transcriptRoot();
    const ranges = root ? findRanges(root, query) : [];
    setResult({ ranges, current: 0 });
    paint(ranges, 0);
  }, [query]);
  function step(direction: 1 | -1) {
    // The conversation may have grown since the last search.
    const root = transcriptRoot();
    const ranges = root ? findRanges(root, query) : [];
    if (!ranges.length) { setResult({ ranges, current: 0 }); paint(ranges, 0); return; }
    const current = ranges.length === result.ranges.length ? (result.current + direction + ranges.length) % ranges.length : 0;
    setResult({ ranges, current });
    paint(ranges, current);
  }
  const total = result.ranges.length;
  return <div className="crew-find" role="search" aria-label={t("appearance.find.label")} data-crew-find="" style={place ?? undefined}>
    <input ref={input} type="search" aria-label={t("appearance.find.label")} placeholder={t("appearance.find.placeholder")} value={query} spellCheck={false}
      onChange={(event) => setQuery(event.target.value)}
      onKeyDown={(event) => {
        if (event.key === "Enter") { event.preventDefault(); step(event.shiftKey ? -1 : 1); }
        else if (event.key === "Escape") { event.preventDefault(); close(); }
      }} />
    <span className="crew-find-count" role="status">{query.trim() ? total ? t("appearance.find.count", { current: result.current + 1, total }) : t("appearance.find.none") : ""}</span>
    <button type="button" className="icon-button" aria-label={t("appearance.find.previous")} title={t("appearance.find.previous")} disabled={!total} onClick={() => step(-1)}><ChevronUp size={15} /></button>
    <button type="button" className="icon-button" aria-label={t("appearance.find.next")} title={t("appearance.find.next")} disabled={!total} onClick={() => step(1)}><ChevronDown size={15} /></button>
    <button type="button" className="icon-button" aria-label={t("appearance.find.close")} title={t("appearance.find.close")} onClick={close}><X size={15} /></button>
  </div>;
}
