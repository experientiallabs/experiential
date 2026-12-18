/** A keycap: 20px tall, 6px radius, 11px sans (so ⌘ ⇧ ⌥ render at the size of letters), subtle fill. One per key. */
export function Kbd({ children }: { children: string }) {
  return <kbd className="ui-kbd">{children}</kbd>;
}

/** Splits a shortcut like "⌘⇧K" or "Ctrl+Shift+K" into keys, for one Kbd each. */
export function shortcutKeys(shortcut: string): string[] {
  if (shortcut.includes("+")) return shortcut.split("+").filter(Boolean);
  return [...shortcut];
}
