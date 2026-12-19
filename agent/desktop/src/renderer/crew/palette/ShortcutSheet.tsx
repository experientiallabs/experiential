import { Fragment, useState } from "react";
import { Button, Dialog, Kbd } from "../../ui/index.js";
import { isMac } from "../shell.js";
import { useT } from "../locales/use-locale.js";
import { crewShortcutGroups, crewShortcuts, groupLabel, type CrewShortcut } from "./shortcuts.js";

/** Key caps for a shortcut (one `Kbd` per key); alternatives side by side, split by a slash. */
export function KeyCaps({ keys }: { keys: readonly (readonly string[])[] }) {
  const t = useT();
  return <span className="crew-keys">
    {keys.map((way, index) => <Fragment key={way.join("+")}>
      {index > 0 && <span className="crew-keys-or"><span aria-hidden="true">/</span><span className="sr-only">{t("shortcuts.or")}</span></span>}
      <span className="crew-keys-way">{way.map((key) => <Kbd key={key}>{key}</Kbd>)}</span>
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

/** Every Crew shortcut from the registry, by group, with a filter (Cmd/Ctrl+/ or ?). The filter takes focus. */
export function ShortcutSheet({ close }: { close(): void }) {
  const t = useT();
  const [returnFocus] = useState(() => document.activeElement instanceof HTMLElement ? document.activeElement : null);
  const [query, setQuery] = useState("");
  function finish() {
    if (returnFocus?.isConnected) returnFocus.focus();
    close();
  }
  const needle = query.trim().toLowerCase();
  const shown = crewShortcuts.filter((entry) => !needle || [entry.description, groupLabel(entry.group), ...(isMac ? entry.keys.mac : entry.keys.other).flat()]
    .some((text) => text.toLowerCase().includes(needle)));
  return <div className="contents" onKeyDown={(event) => {
    const mod = isMac ? event.metaKey : event.ctrlKey;
    if (mod && event.key === "/") { event.preventDefault(); event.stopPropagation(); finish(); }
  }}>
    <Dialog title={t("tour.shortcuts")} onClose={finish} closeLabel={t("inbox.close")} className="crew-shortcuts"
      footer={<>
        <span className="crew-shortcuts-hint">{t("shortcuts.pressHint.before")}<Kbd>?</Kbd>{t("shortcuts.pressHint.after")}</span>
        <Button onClick={finish}>{t("tour.done")}</Button>
      </>}>
      <input className="crew-shortcuts-filter" type="search" aria-label={t("shortcuts.search")} placeholder={t("shortcuts.search")} value={query} onChange={(event) => setQuery(event.target.value)} />
      <ShortcutList shown={shown} />
      {!shown.length && <p className="crew-shortcuts-empty" role="status">{t("shortcuts.noMatch", { query: query.trim() })}</p>}
    </Dialog>
  </div>;
}
