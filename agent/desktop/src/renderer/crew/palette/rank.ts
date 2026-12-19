/** Palette matching and ranking: pure, so the tests read them without a window. */

export type PaletteGroup = "Bots" | "Channels" | "Conversations" | "Messages" | "Commands";
export const paletteGroups: readonly PaletteGroup[] = ["Bots", "Channels", "Conversations", "Messages", "Commands"];
/** The most rows a group shows for a query. */
export const groupCaps: Record<PaletteGroup, number> = { Bots: 6, Channels: 5, Conversations: 8, Messages: 12, Commands: 8 };
/** With an empty query: this many bots, then every command. */
export const EMPTY_QUERY_BOTS = 5;

export interface PaletteEntry {
  id: string;
  group: PaletteGroup;
  label: string;
  /** Other words that find the entry (a bot's role, a thread's bot), weighed below the label. */
  keywords?: readonly string[];
  pinned?: boolean;
  /** When the entry last changed (epoch ms), for the empty-query list. */
  recency?: number;
  /** Shown only for a query (conversations). */
  queryOnly?: boolean;
  /** Already matched elsewhere (message hits): kept in its given order, never scored here. */
  matched?: boolean;
  /** The entry this one opens a part of (a bot's settings section under "Open settings for Nova"): see `foldChildren`. */
  parent?: string;
}

const subsequence = (text: string, query: string) => {
  let at = 0;
  for (const char of text) if (char === query[at]) at += 1;
  return at === query.length;
};

/**
 * How well `text` matches `query`, higher is better, or null for no match. Case-insensitive.
 * Whole text starting with the query beats a word starting with it, which beats every query word
 * appearing somewhere, which beats the query's letters appearing in order.
 */
export function matchScore(text: string, query: string): number | null {
  const haystack = text.toLowerCase().trim(), needle = query.toLowerCase().trim().replace(/\s+/g, " ");
  if (!needle) return 0;
  if (haystack === needle) return 120;
  if (haystack.startsWith(needle)) return 100;
  const words = haystack.split(/[\s\-_/·.,:]+/).filter(Boolean);
  if (words.some((word) => word.startsWith(needle))) return 80;
  const parts = needle.split(" ");
  if (parts.every((part) => haystack.includes(part))) {
    const starts = parts.filter((part) => words.some((word) => word.startsWith(part))).length;
    return 60 + Math.min(starts, 10);
  }
  if (subsequence(haystack.replace(/\s+/g, ""), needle.replace(/ /g, ""))) return 20;
  return null;
}

/** An entry's best score over its label and (at half weight) its keywords. */
export function entryScore(entry: PaletteEntry, query: string): number | null {
  let best = matchScore(entry.label, query);
  for (const keyword of entry.keywords ?? []) {
    const score = matchScore(keyword, query);
    if (score !== null && (best === null || score / 2 > best)) best = score / 2;
  }
  return best;
}

export interface PaletteSection<T extends PaletteEntry> { group: PaletteGroup; items: T[] }

/**
 * The groups the palette shows, in their fixed order, empty ones left out. An empty query shows
 * pinned then most recent bots, then the commands. A query ranks each group by score (ties keep
 * the entries' order) and caps it.
 */
export function rankEntries<T extends PaletteEntry>(entries: readonly T[], query: string): PaletteSection<T>[] {
  const empty = !query.trim();
  return paletteGroups.map((group): PaletteSection<T> => {
    const members = entries.filter((entry) => entry.group === group);
    if (empty) {
      if (group === "Bots") {
        const ordered = members.map((entry, index) => ({ entry, index }))
          .sort((a, b) => Number(b.entry.pinned ?? false) - Number(a.entry.pinned ?? false) || (b.entry.recency ?? 0) - (a.entry.recency ?? 0) || a.index - b.index);
        return { group, items: ordered.slice(0, EMPTY_QUERY_BOTS).map(({ entry }) => entry) };
      }
      return { group, items: group === "Commands" ? members.filter((entry) => !entry.queryOnly) : [] };
    }
    const scored = members.flatMap((entry, index) => {
      const score = entry.matched ? 0 : entryScore(entry, query);
      return score === null ? [] : [{ entry, index, score }];
    }).sort((a, b) => b.score - a.score || a.index - b.index);
    return { group, items: scored.slice(0, groupCaps[group]).map(({ entry }) => entry) };
  }).filter((section) => section.items.length > 0);
}

/**
 * Folds parts under their parent: when two or more entries of one parent show, they leave the list
 * and the parent row stands for them (taking the first part's place when the query did not match
 * it), unless that parent is `expanded`, which lists the parts right under it. `folded` counts the
 * hidden parts of each folded parent. One part alone stays a plain row.
 */
export function foldChildren<T extends PaletteEntry>(sections: readonly PaletteSection<T>[], all: readonly T[], expanded: ReadonlySet<string>):
  { sections: PaletteSection<T>[]; folded: Map<string, number> } {
  const folded = new Map<string, number>();
  const result = sections.map((section): PaletteSection<T> => {
    const parts = new Map<string, T[]>();
    for (const item of section.items) if (item.parent) parts.set(item.parent, [...parts.get(item.parent) ?? [], item]);
    const items: T[] = [];
    const placed = new Set<string>();
    for (const item of section.items) {
      const parentId = item.parent;
      const siblings = parentId ? parts.get(parentId)! : [];
      if (!parentId || siblings.length < 2) {
        if (placed.has(item.id)) continue;
        items.push(item); placed.add(item.id);
        const own = parts.get(item.id);
        if (own && own.length >= 2 && expanded.has(item.id)) for (const part of own) { items.push(part); placed.add(part.id); }
        continue;
      }
      if (placed.has(parentId)) continue;
      const parent = section.items.find((entry) => entry.id === parentId) ?? all.find((entry) => entry.id === parentId);
      if (!parent) { items.push(item); continue; }
      items.push(parent); placed.add(parentId);
      if (expanded.has(parentId)) for (const part of siblings) { items.push(part); placed.add(part.id); }
      else { folded.set(parentId, siblings.length); for (const part of siblings) placed.add(part.id); }
    }
    for (const [parentId, siblings] of parts) if (siblings.length >= 2 && !expanded.has(parentId) && placed.has(parentId)) folded.set(parentId, siblings.length);
    return { group: section.group, items };
  });
  return { sections: result, folded };
}

/** The rows in display order, for arrow-key movement. */
export function flatten<T extends PaletteEntry>(sections: readonly PaletteSection<T>[]): T[] {
  return sections.flatMap((section) => section.items);
}

/** The highlighted row after an arrow press, wrapping. */
export function moveHighlight(index: number, count: number, step: 1 | -1): number {
  if (count <= 0) return -1;
  return ((index < 0 ? (step > 0 ? -1 : count) : index) + step + count) % count;
}
