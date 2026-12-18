/** One tab of a profile panel's row. */
export interface TabRowItem { id: string; label: string }

/**
 * Drops repeated labels: the first tab with a label keeps it, later ones are left out. A panel
 * never shows two tabs of one name ("Library" from the panel and from a feature). The strip itself is `ui/Tabs`.
 */
export function uniqueTabs<T extends TabRowItem>(tabs: readonly T[]): T[] {
  const seen = new Set<string>();
  return tabs.filter((tab) => { const key = tab.label.trim().toLowerCase(); if (seen.has(key)) return false; seen.add(key); return true; });
}
