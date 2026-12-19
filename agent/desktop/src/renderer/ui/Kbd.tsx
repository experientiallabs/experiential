/**
 * A keycap: 20px tall, 6px radius, 11px sans (so ⌘ ⇧ ⌥ render at the size of letters), subtle fill.
 * `children` is one key; `keys` is a whole shortcut in ONE cap ("⌘," or "⌘⇧K"), its keys 4px apart,
 * which is how a shortcut is shown (menus, the palette, the shortcut list).
 */
export function Kbd({ children, keys }: { children?: string; keys?: readonly string[] }) {
  if (keys) return <kbd className="ui-kbd">{keys.map((key, index) => <span key={index}>{key}</span>)}</kbd>;
  return <kbd className="ui-kbd">{children}</kbd>;
}

/** Splits a shortcut like "⌘⇧K" or "Ctrl+Shift+K" into keys, for one Kbd each. */
export function shortcutKeys(shortcut: string): string[] {
  if (shortcut.includes("+")) return shortcut.split("+").filter(Boolean);
  return [...shortcut];
}
