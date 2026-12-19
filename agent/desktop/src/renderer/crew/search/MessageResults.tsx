import { useMemo, useRef, type JSX, type KeyboardEvent } from "react";
import { Wrench } from "lucide-react";
import type { CrewSearchHit } from "../../../shared.js";
import { BotAvatar, ChannelAvatar, type AvatarSize } from "../Avatar.js";
import { shortTime, useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";
import { hitLabel, hitOwner, openHit, searchable, snippetParts, useMessageSearch, type SearchShell } from "./hits.js";

/** The snippet with its match marked. */
export function HitSnippet({ hit, className }: { hit: Pick<CrewSearchHit, "snippet" | "match">; className?: string }): JSX.Element {
  const [before, match, after] = snippetParts(hit);
  return <span className={className}>{before}{match && <mark className="crew-search-mark">{match}</mark>}{after}</span>;
}

/** A hit with what the row shows; hits whose chat left the roster are dropped. */
export function useHitRows(hits: readonly CrewSearchHit[] | undefined) {
  const { roster } = useCrewView();
  return useMemo(() => (hits ?? []).flatMap((hit) => {
    const owner = hitOwner(hit, roster);
    if (!owner) return [];
    const name = owner.kind === "bot" ? owner.bot.name : owner.channel.name;
    const avatar = (size: AvatarSize) => owner.kind === "bot" ? <BotAvatar bot={owner.bot} size={size} /> : <ChannelAvatar size={size} />;
    return [{ hit, label: hitLabel(name, hit.title), avatar }];
  }), [hits, roster]);
}

const SIDEBAR_LIMIT = 40;

/** Message hits under the sidebar list, for a query of 2 or more characters. `onOpen` runs after a hit opens (to clear the search). */
export function MessageResults({ query, onOpen }: { query: string; onOpen(): void }): JSX.Element | null {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell() as SearchShell;
  const search = useMessageSearch(query, { delay: 250, limit: SIDEBAR_LIMIT });
  const rows = useHitRows(search.result?.hits);
  const list = useRef<HTMLUListElement>(null);
  if (!searchable(query)) return null;

  const open = (hit: CrewSearchHit) => { openHit(hit, view, shell); onOpen(); };
  // Arrows move between the hits; Tab leaves the list.
  function onKeyDown(event: KeyboardEvent<HTMLUListElement>) {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    const buttons = [...(list.current?.querySelectorAll<HTMLButtonElement>("button.crew-search-hit") ?? [])];
    const at = buttons.indexOf(document.activeElement as HTMLButtonElement);
    if (at < 0) return;
    event.preventDefault();
    buttons[Math.min(buttons.length - 1, Math.max(0, at + (event.key === "ArrowDown" ? 1 : -1)))]?.focus();
  }

  const trimmed = query.trim();
  const answered = search.result && search.answered === trimmed;
  return <section className="crew-search-results" aria-label={t("shellui.search.messages")} aria-busy={search.loading}>
    <h3 className="crew-search-heading">{t("shellui.search.messages")}{search.result?.more && <span className="crew-search-count"> · {SIDEBAR_LIMIT}+</span>}</h3>
    {search.failed && !search.loading && <p className="crew-search-note">
      {t("shellui.search.failed")} <button type="button" className="crew-search-retry" onClick={search.retry}>{t("shellui.search.retry")}</button>
    </p>}
    {answered && !rows.length && !search.loading && <p className="crew-search-note">{t("shellui.search.noMatch", { query: trimmed })}</p>}
    {rows.length > 0 && <ul ref={list} className="crew-search-list" onKeyDown={onKeyDown}>
      {rows.map(({ hit, label, avatar }) => <li key={`${hit.conversationId}:${hit.runId}:${hit.at}:${hit.kind}:${hit.match[0]}`}>
        <button type="button" className="crew-search-hit" onClick={() => open(hit)}>
          {avatar(24)}
          <span className="crew-search-hit-body">
            <span className="crew-search-hit-top">
              <span className="crew-search-hit-name">{label}</span>
              {hit.kind === "tool" && <Wrench size={12} className="crew-search-tool" aria-label={t("shellui.search.tool")} />}
              <span className="crew-search-hit-time">{shortTime(hit.at)}</span>
            </span>
            <HitSnippet hit={hit} className="crew-search-snippet" />
          </span>
        </button>
      </li>)}
    </ul>}
  </section>;
}
