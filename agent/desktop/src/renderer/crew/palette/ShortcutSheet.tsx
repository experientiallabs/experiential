import { Fragment, useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { isMac } from "../shell.js";
import { useT } from "../locales/use-locale.js";
import { crewShortcutGroups, crewShortcuts, groupLabel, type CrewShortcut } from "./shortcuts.js";

/** Key caps for a shortcut; alternatives side by side, split by a slash. */
export function KeyCaps({ keys }: { keys: readonly (readonly string[])[] }) {
  const t = useT();
  return <span className="crew-keys">
    {keys.map((way, index) => <Fragment key={way.join("+")}>
      {index > 0 && <span className="crew-keys-or"><span aria-hidden="true">/</span><span className="sr-only">{t("shortcuts.or")}</span></span>}
      <span className="crew-keys-way">{way.map((key) => <kbd key={key}>{key}</kbd>)}</span>
    </Fragment>)}
  </span>;
}

/** Every registry shortcut by group: the sheet's body and Settings > Help's list. */
export function ShortcutList({ shown = crewShortcuts }: { shown?: readonly CrewShortcut[] }) {
  return <>{crewShortcutGroups.map((group) => {
    const rows = shown.filter((entry) => entry.group === group);
    return rows.length ? <section key={group} className="crew-shortcuts-group" aria-labelledby={`crew-shortcuts-${group}`}>
      <h3 id={`crew-shortcuts-${group}`}>{groupLabel(group)}</h3>
      <ul>{rows.map((entry) => <li key={entry.id} data-shortcut={entry.id}>
        <span>{entry.description}</span>
        <KeyCaps keys={isMac ? entry.keys.mac : entry.keys.other} />
      </li>)}</ul>
    </section> : null;
  })}</>;
}

/** Every Crew shortcut from the registry, by group, with a filter (Cmd/Ctrl+/ or ?). */
export function ShortcutSheet({ close }: { close(): void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const [returnFocus] = useState(() => document.activeElement instanceof HTMLElement ? document.activeElement : null);
  const [query, setQuery] = useState("");
  useEffect(() => {
    const element = dialog.current;
    if (element && !element.open) element.showModal();
  }, []);
  function finish() {
    if (returnFocus?.isConnected) returnFocus.focus();
    close();
  }
  const needle = query.trim().toLowerCase();
  const shown = crewShortcuts.filter((entry) => !needle || [entry.description, groupLabel(entry.group), ...(isMac ? entry.keys.mac : entry.keys.other).flat()]
    .some((text) => text.toLowerCase().includes(needle)));
  return <dialog ref={dialog} className="crew-shortcuts" aria-labelledby="crew-shortcuts-title"
    onCancel={(event) => { event.preventDefault(); finish(); }}
    onKeyDown={(event) => {
      const mod = isMac ? event.metaKey : event.ctrlKey;
      if (event.key === "Escape" || (mod && event.key === "/")) { event.preventDefault(); event.stopPropagation(); finish(); }
    }}
    onMouseDown={(event) => { if (event.target === dialog.current) finish(); }}>
    <header>
      <h2 id="crew-shortcuts-title">{t("tour.shortcuts")}</h2>
      <button type="button" className="icon-button ms-auto" aria-label={t("inbox.close")} onClick={finish}><X size={16} /></button>
    </header>
    <div className="crew-shortcuts-filter">
      <input autoFocus type="search" aria-label={t("shortcuts.search")} placeholder={t("shortcuts.search")} value={query} onChange={(event) => setQuery(event.target.value)} />
    </div>
    <div className="crew-shortcuts-body">
      <ShortcutList shown={shown} />
      {!shown.length && <p className="crew-shortcuts-empty" role="status">{t("shortcuts.noMatch", { query: query.trim() })}</p>}
    </div>
    <footer>
      <span>{t("shortcuts.pressHint.before")}<kbd>?</kbd>{t("shortcuts.pressHint.after")}</span>
      <button type="button" className="button ms-auto" onClick={finish}>{t("tour.done")}</button>
    </footer>
  </dialog>;
}
