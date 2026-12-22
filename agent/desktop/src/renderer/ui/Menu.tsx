import { useEffect, useRef, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Check, ChevronRight } from "lucide-react";
import { floatingHost, inlineSign, rectOf, useFloatingPosition, type Align, type Anchor, type Side } from "./position.js";

/** One row of a menu. Items run, headings label a section, separators split groups, `submenu` flies out toward the inline end (right, or left in a right-to-left window). */
export interface MenuItem {
  kind?: "item"; id: string; label: string; hint?: string; icon?: ReactNode; shortcut?: string;
  danger?: boolean; disabled?: boolean; checked?: boolean; run?(): void; submenu?: MenuEntry[];
}
export type MenuEntry =
  | MenuItem
  | { kind: "heading"; id: string; label: string }
  | { kind: "separator"; id: string };

type Item = MenuItem;
const isItem = (entry: MenuEntry): entry is Item => entry.kind === undefined || entry.kind === "item";

/** Whether a row's 16px icon gutter is drawn: all rows of a menu get it, or none (a check counts as an icon). */
export function menuHasGutter(entries: readonly MenuEntry[]): boolean {
  return entries.some((entry) => isItem(entry) && (entry.icon !== undefined || entry.checked !== undefined));
}

/** The next row a typed prefix moves to: a longer prefix may stay put, a new letter moves on. */
export function typeAheadIndex(labels: readonly string[], text: string, current: number): number | undefined {
  const from = text.length > 1 ? Math.max(current, 0) : current + 1;
  for (let offset = 0; offset < labels.length; offset++) {
    const at = (from + offset) % labels.length;
    if (labels[at]?.toLowerCase().startsWith(text)) return at;
  }
  return undefined;
}

/**
 * A floating menu in a portal (never clipped by a scroll container). Arrow keys, Home/End and type-ahead
 * move; Enter or Space picks; the inline-end arrow (ArrowRight, ArrowLeft in RTL) opens a submenu and the other
 * closes it; Escape and Tab close
 * and hand focus back to the opener. Clicking outside closes.
 */
export function Menu({ entries, anchor, label, close, side = "below", align = "start", parentClose, width, maxHeight }: {
  entries: readonly MenuEntry[]; anchor: Anchor; label: string; close(): void; side?: Side; align?: Align;
  /** The tallest it may be (a long Select list); it flips to the roomier side and scrolls past this. */
  maxHeight?: number;
  /** At least this wide (a Select's menu matches its field), never wider than the window allows. */
  width?: number;
  /** Set on a submenu: picking a row closes the whole chain. */
  parentClose?(): void;
}) {
  const list = useRef<HTMLDivElement>(null);
  const opener = useRef<Element | null>(typeof document === "undefined" ? null : document.activeElement);
  const host = useRef(typeof document === "undefined" ? null : floatingHost(opener.current));
  const typed = useRef({ text: "", at: 0 });
  const [sub, setSub] = useState<{ id: string; anchor: Anchor } | null>(null);
  const placement = useFloatingPosition(list, anchor, { side, align, ...(maxHeight ? { maxHeight } : {}) });
  const closeAll = parentClose ?? close;
  const rows = () => [...list.current?.querySelectorAll<HTMLButtonElement>(":scope > [role^=menuitem]:not([disabled])") ?? []];

  useEffect(() => { if (placement) rows()[0]?.focus({ preventScroll: true }); }, [placement !== null]);

  const closeRef = useRef(close);
  closeRef.current = close;
  useEffect(() => {
    if (parentClose) return;
    // A press on the button that opened the menu is left to that button's own toggle, so a second click closes it instead of reopening it.
    const outside = (event: PointerEvent) => {
      const target = event.target as Element | null;
      if (target?.closest?.("[data-ui-menu]") || (opener.current instanceof HTMLElement && opener.current !== document.body && target instanceof Node && opener.current.contains(target))) return;
      closeRef.current();
    };
    const dismiss = () => closeRef.current();
    window.addEventListener("pointerdown", outside, true);
    window.addEventListener("blur", dismiss);
    window.addEventListener("resize", dismiss);
    return () => {
      window.removeEventListener("pointerdown", outside, true);
      window.removeEventListener("blur", dismiss);
      window.removeEventListener("resize", dismiss);
      // Back to the opener only when focus went nowhere: an item that moved focus (a Rename field) keeps it.
      const now = document.activeElement;
      const lost = !now || now === document.body || !!list.current?.contains(now);
      if (lost && opener.current instanceof HTMLElement && document.contains(opener.current)) opener.current.focus({ preventScroll: true });
    };
  }, [parentClose]);

  function openSub(entry: Item, row: HTMLElement) { if (entry.submenu) setSub({ id: entry.id, anchor: rectOf(row) }); }

  function keyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.target instanceof Node && !list.current?.contains(event.target)) return;
    const all = rows();
    const index = all.indexOf(document.activeElement as HTMLButtonElement);
    const move = (next: number) => { all[(next + all.length) % all.length]?.focus(); event.preventDefault(); };
    const current = entries.find((entry) => isItem(entry) && entry.id === all[index]?.dataset.id);
    const forward = inlineSign(event.currentTarget) === 1 ? "ArrowRight" : "ArrowLeft";
    const key = event.key === "ArrowRight" || event.key === "ArrowLeft" ? (event.key === forward ? "inline-end" : "inline-start") : event.key;
    switch (key) {
      case "ArrowDown": move(index + 1); break;
      case "ArrowUp": move(index - 1); break;
      case "Home": move(0); break;
      case "End": move(all.length - 1); break;
      case "inline-end": if (current && isItem(current) && current.submenu && all[index]) { event.preventDefault(); openSub(current, all[index]); } break;
      case "inline-start": if (parentClose) { event.preventDefault(); event.stopPropagation(); close(); } break;
      case "Escape": case "Tab": event.preventDefault(); event.stopPropagation(); close(); break;
      default:
        if (event.key.length !== 1 || !/\S/.test(event.key) || event.metaKey || event.ctrlKey) return;
        const now = Date.now();
        const text = now - typed.current.at < 700 ? typed.current.text + event.key.toLowerCase() : event.key.toLowerCase();
        typed.current = { text, at: now };
        const match = typeAheadIndex(all.map((row) => row.dataset.label ?? ""), text, index);
        if (match !== undefined) move(match);
    }
  }

  const gutter = menuHasGutter(entries);
  const subEntries = sub ? entries.find((entry): entry is Item => isItem(entry) && entry.id === sub.id)?.submenu : undefined;
  return createPortal(<div ref={list} role="menu" aria-label={label} className="ui-menu" data-ui-menu="" data-gutter={gutter || undefined}
    onKeyDown={keyDown} onContextMenu={(event) => event.preventDefault()}
    style={{ ...(width ? { minWidth: `min(${Math.round(width)}px, 100vw - 16px)`, maxWidth: `max(320px, min(${Math.round(width)}px, 100vw - 16px))` } : {}),
      ...(placement ? { left: placement.left, top: placement.top, maxHeight: placement.maxHeight } : { left: 0, top: 0, visibility: "hidden" }) }}>
    {entries.map((entry) => {
      if (entry.kind === "separator") return <hr key={entry.id} />;
      if (entry.kind === "heading") return <p key={entry.id} className="ui-menu-heading">{entry.label}</p>;
      const pick = (event: MouseEvent<HTMLButtonElement>) => {
        if (entry.submenu) { openSub(entry, event.currentTarget); return; }
        closeAll();
        entry.run?.();
      };
      return <button key={entry.id} type="button" role={entry.checked === undefined ? "menuitem" : "menuitemcheckbox"} aria-checked={entry.checked}
        aria-haspopup={entry.submenu ? "menu" : undefined} aria-expanded={entry.submenu ? sub?.id === entry.id : undefined}
        data-id={entry.id} data-label={entry.label} data-danger={entry.danger || undefined} disabled={entry.disabled}
        onClick={pick} onPointerEnter={(event) => { if (entry.submenu) openSub(entry, event.currentTarget); else if (sub) setSub(null); }}>
        {gutter && <span className="ui-menu-icon" aria-hidden="true">{entry.checked ? <Check size={16} /> : entry.icon}</span>}
        <span className="ui-menu-text">
          <span className="ui-menu-label">{entry.label}</span>
          {entry.hint && <span className="ui-menu-hint">{entry.hint}</span>}
        </span>
        {entry.shortcut && <kbd className="ui-menu-shortcut" aria-hidden="true">{entry.shortcut}</kbd>}
        {entry.submenu && <ChevronRight className="ui-menu-chevron" size={14} aria-hidden="true" />}
      </button>;
    })}
    {sub && subEntries && <Menu entries={subEntries} anchor={sub.anchor} label={label} side="right"
      close={() => { setSub(null); list.current?.querySelector<HTMLElement>(`[data-id="${CSS.escape(sub.id)}"]`)?.focus(); }} parentClose={closeAll} />}
  </div>, host.current ?? document.body);
}

/** Open/close state for a menu anchored to its trigger or to a pointer position. */
export function useMenu() {
  const [anchor, setAnchor] = useState<Anchor | null>(null);
  return {
    anchor,
    open: (target: Anchor | Element) => setAnchor(target instanceof Element ? rectOf(target) : target),
    toggle: (target: Element) => setAnchor((current) => current ? null : rectOf(target)),
    close: () => setAnchor(null),
  };
}

/** Right click (or the context-menu key) on `children` opens the same menu at the pointer. */
export function ContextMenu({ entries, label, children, className }: { entries: readonly MenuEntry[]; label: string; children: ReactNode; className?: string }) {
  const menu = useMenu();
  return <div className={className} onContextMenu={(event) => {
    event.preventDefault();
    // The context-menu key fires with no pointer position; open under the focused element instead.
    menu.open(event.clientX || event.clientY ? { x: event.clientX, y: event.clientY } : event.target as Element);
  }}>
    {children}
    {menu.anchor && <Menu entries={entries} anchor={menu.anchor} label={label} close={menu.close} />}
  </div>;
}

/** The platform's modifier name for shortcuts shown in menus and tooltips. */
export const MOD = typeof navigator !== "undefined" && /Mac/.test(navigator.platform) ? "⌘" : "Ctrl+";
