import { useEffect, useRef, useState, type JSX } from "react";
import { ChevronDown, ChevronUp, X } from "lucide-react";
import { useCrewShell } from "../shell.js";
import { stepIndex, searchable, useMessageSearch, type SearchShell } from "./hits.js";

const FIND_LIMIT = 100;

/**
 * The find bar over a chat's transcript (Cmd/Ctrl+F). Hits run newest first, so the first is the
 * latest message and Next moves up the conversation (to older messages). Each jump lands through `shell.reveal`.
 */
export function FindBar({ conversationId, close }: { conversationId: string; close(): void }): JSX.Element {
  const shell = useCrewShell() as SearchShell;
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(-1);
  const search = useMessageSearch(query, { delay: 180, limit: FIND_LIMIT, conversationId });
  const hits = search.result?.hits ?? [];
  const reveal = useRef(shell.reveal);
  reveal.current = shell.reveal;

  // A new answer jumps to its first hit.
  useEffect(() => {
    const first = search.result?.hits[0];
    setIndex(first ? 0 : -1);
    if (first) reveal.current?.(first);
  }, [search.result]);

  function go(step: 1 | -1) {
    const next = stepIndex(index, hits.length, step);
    if (next < 0) return;
    setIndex(next);
    reveal.current?.(hits[next]!);
  }

  const ready = searchable(query) && !!search.result && search.answered === query.trim();
  const status = search.failed ? "" : !ready ? "" : hits.length ? `${index + 1} of ${hits.length}` : "No results";
  return <div className="crew-find" role="search" aria-label="Find">
    <input autoFocus type="search" aria-label="Find in this conversation" placeholder="Find in this conversation" value={query} spellCheck={false}
      onChange={(event) => setQuery(event.target.value)}
      onKeyDown={(event) => {
        if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); close(); }
        else if (event.key === "Enter" && !event.nativeEvent.isComposing) { event.preventDefault(); go(event.shiftKey ? -1 : 1); }
      }} />
    <span className="crew-find-status" role="status">{status}</span>
    {search.failed && !search.loading && <span className="crew-find-failed">
      Couldn't search. <button type="button" className="crew-search-retry" onClick={search.retry}>Try again</button>
    </span>}
    <button type="button" className="icon-button" aria-label="Previous" disabled={hits.length < 2} onClick={() => go(-1)}><ChevronDown size={14} /></button>
    <button type="button" className="icon-button" aria-label="Next" disabled={hits.length < 2} onClick={() => go(1)}><ChevronUp size={14} /></button>
    <button type="button" className="icon-button" aria-label="Close" onClick={close}><X size={14} /></button>
  </div>;
}
