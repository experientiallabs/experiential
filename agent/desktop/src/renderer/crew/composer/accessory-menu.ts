import { createContext, useContext, useLayoutEffect } from "react";
import type { MenuEntry } from "../../ui/index.js";

/** Where the accessories of one message box put their rows: the box's "+" menu. */
export interface ComposerMenuRegistry { set(id: string, order: number, entries: readonly MenuEntry[] | null): void }

export const ComposerMenuContext = createContext<ComposerMenuRegistry | null>(null);

/** What the "+" menu redraws on: each row's words and state, never its handlers (they change every render). */
export function menuShape(entries: readonly MenuEntry[] | null): string {
  if (!entries) return "";
  return JSON.stringify(entries.map((entry) => entry.kind === "separator" ? "-"
    : entry.kind === "heading" ? ["h", entry.label]
    : [entry.id, entry.label, entry.hint ?? "", entry.shortcut ?? "", entry.checked ?? null, entry.disabled ?? false, entry.danger ?? false, menuShape(entry.submenu ?? null)]));
}

/**
 * Puts an accessory's rows (icon and label, a submenu where it has choices) in the message box's
 * "+" menu while the accessory is mounted, so the box itself shows only "+", the model and send.
 * The accessory then renders only state that must stay visible while it is set (a recording, a
 * pinned place). `order` below 100 lists the row with what adds to the message (attach, dictation),
 * 100 and above with how the chat runs (approvals, where it works, usage). Returns false outside a
 * message box, where the accessory draws its own control.
 */
export function useComposerMenu(id: string, entries: readonly MenuEntry[] | null, order = 100): boolean {
  const registry = useContext(ComposerMenuContext);
  // Every render: the rows' handlers close over the accessory's current state.
  useLayoutEffect(() => { registry?.set(id, order, entries); });
  useLayoutEffect(() => () => registry?.set(id, order, null), [registry, id, order]);
  return registry !== null;
}
