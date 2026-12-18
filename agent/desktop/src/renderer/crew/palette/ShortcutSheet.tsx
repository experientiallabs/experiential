import { Fragment, useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { isMac } from "../shell.js";
import { crewShortcutGroups, crewShortcuts } from "./shortcuts.js";

/** Key caps for a shortcut; alternatives side by side, split by a slash. */
export function KeyCaps({ keys }: { keys: readonly (readonly string[])[] }) {
  return <span className="crew-keys">
    {keys.map((way, index) => <Fragment key={way.join("+")}>
      {index > 0 && <span className="crew-keys-or"><span aria-hidden="true">/</span><span className="sr-only">or</span></span>}
      <span className="crew-keys-way">{way.map((key) => <kbd key={key}>{key}</kbd>)}</span>
    </Fragment>)}
  </span>;
}

/** Every Crew shortcut from the registry, by group, with a filter. */
export function ShortcutSheet({ close }: { close(): void }) {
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
  const shown = crewShortcuts.filter((shortcut) => !needle || [shortcut.description, shortcut.group, ...(isMac ? shortcut.keys.mac : shortcut.keys.other).flat()]
    .some((text) => text.toLowerCase().includes(needle)));
  return <dialog ref={dialog} className="crew-shortcuts" aria-labelledby="crew-shortcuts-title"
    onCancel={(event) => { event.preventDefault(); finish(); }}
    onKeyDown={(event) => {
      const mod = isMac ? event.metaKey : event.ctrlKey;
      if (event.key === "Escape" || (mod && event.key === "/")) { event.preventDefault(); event.stopPropagation(); finish(); }
    }}
    onMouseDown={(event) => { if (event.target === dialog.current) finish(); }}>
    <header>
      <h2 id="crew-shortcuts-title">Keyboard shortcuts</h2>
      <button type="button" className="icon-button ml-auto" aria-label="Close" onClick={finish}><X size={16} /></button>
    </header>
    <div className="crew-shortcuts-filter">
      <input autoFocus type="search" aria-label="Search shortcuts" placeholder="Search shortcuts" value={query} onChange={(event) => setQuery(event.target.value)} />
    </div>
    <div className="crew-shortcuts-body">
      {crewShortcutGroups.map((group) => {
        const rows = shown.filter((shortcut) => shortcut.group === group);
        return rows.length ? <section key={group} aria-labelledby={`crew-shortcuts-${group}`}>
          <h3 id={`crew-shortcuts-${group}`}>{group}</h3>
          <ul>{rows.map((shortcut) => <li key={shortcut.id} data-shortcut={shortcut.id}>
            <span>{shortcut.description}</span>
            <KeyCaps keys={isMac ? shortcut.keys.mac : shortcut.keys.other} />
          </li>)}</ul>
        </section> : null;
      })}
      {!shown.length && <p className="crew-shortcuts-empty" role="status">{`No shortcuts match “${query.trim()}”`}</p>}
    </div>
    <footer>
      <span>Press <kbd>?</kbd> when not typing to open</span>
      <button type="button" className="button ml-auto" onClick={finish}>Done</button>
    </footer>
  </dialog>;
}
