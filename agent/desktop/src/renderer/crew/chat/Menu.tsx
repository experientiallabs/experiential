import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { createPortal } from "react-dom";

/** One row of a menu. A row without `run` and with `heading` is a section title. */
export type MenuEntry =
  | { kind?: "item"; id: string; label: string; hint?: string; icon?: ReactNode; danger?: boolean; disabled?: boolean; checked?: boolean; shortcut?: string; run(): void }
  | { kind: "heading"; id: string; label: string }
  | { kind: "separator"; id: string };

export type MenuAnchor = { x: number; y: number } | DOMRect;

/**
 * A floating menu: arrow keys, Home/End and type-ahead move, Enter picks, Escape and Tab close and
 * hand focus back to what opened it. Opens at a point (right click) or under a rectangle (a button).
 */
export function Menu({ entries, anchor, label, close, align = "start", placement = "below" }: {
  entries: MenuEntry[]; anchor: MenuAnchor; label: string; close(): void; align?: "start" | "end"; placement?: "below" | "above";
}) {
  const list = useRef<HTMLDivElement>(null);
  const opener = useRef<Element | null>(document.activeElement);
  // A menu opened inside a modal dialog lives in that dialog's top layer, or the dialog would cover it.
  const layer = useRef<Element>(opener.current?.closest("dialog[open]") ?? document.body);
  const [position, setPosition] = useState<{ left: number; top: number } | null>(null);
  const typed = useRef({ text: "", at: 0 });
  const items = () => [...list.current?.querySelectorAll<HTMLButtonElement>("[role=menuitem]:not([disabled])") ?? []];

  useLayoutEffect(() => {
    const menu = list.current;
    if (!menu) return;
    const { width, height } = menu.getBoundingClientRect();
    const rect = "width" in anchor ? anchor : { left: anchor.x, right: anchor.x, top: anchor.y, bottom: anchor.y };
    let left = align === "end" ? rect.right - width : rect.left;
    let top = placement === "above" ? rect.top - height - 4 : rect.bottom + 4;
    if (top + height > window.innerHeight - 8) top = Math.max(8, rect.top - height - 4);
    if (top < 8) top = Math.min(window.innerHeight - height - 8, rect.bottom + 4);
    left = Math.min(Math.max(8, left), window.innerWidth - width - 8);
    setPosition({ left, top });
    items()[0]?.focus({ preventScroll: true });
  }, [anchor, align, placement]);

  const closeRef = useRef(close);
  closeRef.current = close;
  useEffect(() => {
    const outside = (event: PointerEvent) => { if (!list.current?.contains(event.target as Node)) closeRef.current(); };
    const blur = () => closeRef.current();
    window.addEventListener("pointerdown", outside, true);
    window.addEventListener("blur", blur);
    window.addEventListener("resize", blur);
    return () => {
      window.removeEventListener("pointerdown", outside, true);
      window.removeEventListener("blur", blur);
      window.removeEventListener("resize", blur);
      // Back to the opener only when focus went nowhere: an item that moved focus (Rename's field) keeps it.
      const now = document.activeElement;
      const lost = !now || now === document.body || list.current?.contains(now);
      if (lost && opener.current instanceof HTMLElement && document.contains(opener.current)) opener.current.focus({ preventScroll: true });
    };
  }, []);

  function keyDown(event: KeyboardEvent) {
    const all = items();
    const index = all.indexOf(document.activeElement as HTMLButtonElement);
    const move = (next: number) => { all[(next + all.length) % all.length]?.focus(); event.preventDefault(); };
    if (event.key === "ArrowDown") move(index + 1);
    else if (event.key === "ArrowUp") move(index - 1);
    else if (event.key === "Home") move(0);
    else if (event.key === "End") move(all.length - 1);
    else if (event.key === "Escape" || event.key === "Tab") { event.preventDefault(); close(); }
    else if (event.key.length === 1 && /\S/.test(event.key) && !event.metaKey && !event.ctrlKey) {
      const now = Date.now();
      typed.current = { text: now - typed.current.at < 700 ? typed.current.text + event.key.toLowerCase() : event.key.toLowerCase(), at: now };
      // A longer prefix may stay on the current row; a new letter moves on to the next match.
      const from = typed.current.text.length > 1 ? index : index + 1;
      const order = [...all.keys()].map((offset) => (from + offset) % all.length);
      const match = order.find((at) => all[at]?.dataset.label?.toLowerCase().startsWith(typed.current.text));
      if (match !== undefined) move(match);
    }
  }

  return createPortal(<div ref={list} role="menu" aria-label={label} className="crew-chat-menu" onKeyDown={keyDown}
    style={position ? { left: position.left, top: position.top } : { left: -9999, top: -9999 }} onContextMenu={(event) => event.preventDefault()}>
    {entries.map((entry) => {
      if (entry.kind === "separator") return <hr key={entry.id} />;
      if (entry.kind === "heading") return <p key={entry.id} className="crew-chat-menu-heading">{entry.label}</p>;
      return <button key={entry.id} type="button" role={entry.checked === undefined ? "menuitem" : "menuitemcheckbox"} aria-checked={entry.checked}
        data-label={entry.label} data-danger={entry.danger || undefined} disabled={entry.disabled}
        onClick={() => { close(); entry.run(); }}>
        {entry.icon && <span className="crew-chat-menu-icon" aria-hidden="true">{entry.icon}</span>}
        <span className="min-w-0 flex-1">
          <span className="block truncate">{entry.label}</span>
          {entry.hint && <span className="block truncate text-[12px] text-muted">{entry.hint}</span>}
        </span>
        {entry.shortcut && <kbd className="crew-chat-kbd">{entry.shortcut}</kbd>}
      </button>;
    })}
  </div>, layer.current);
}

/** Open/close state for a menu anchored to its trigger button or a pointer position. */
export function useMenu() {
  const [anchor, setAnchor] = useState<MenuAnchor | null>(null);
  return {
    anchor,
    open: (target: MenuAnchor | HTMLElement) => setAnchor(target instanceof HTMLElement ? target.getBoundingClientRect() : target),
    close: () => setAnchor(null),
    toggle: (target: HTMLElement) => setAnchor((current) => current ? null : target.getBoundingClientRect()),
  };
}

/** The platform's modifier name for shortcuts shown in menus and tooltips. */
export const MOD = typeof navigator !== "undefined" && /Mac/.test(navigator.platform) ? "⌘" : "Ctrl+";
