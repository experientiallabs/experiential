/** One slot of the Crew window: an ordered list of entries that features add from their own files. */
export interface Slot<T extends { id: string; order?: number }> {
  readonly name: string;
  /** Adds an entry. Ids are unique within a slot; a duplicate is a programming error. */
  register(entry: T): void;
  /** The entries by `order` (default 100), then by registration. */
  entries(): readonly T[];
  /** For tests: removes an entry. */
  unregister(id: string): void;
}

export function defineSlot<T extends { id: string; order?: number }>(name: string): Slot<T> {
  let list: T[] = [];
  let sorted: T[] | null = null;
  return {
    name,
    register(entry) {
      if (!/^[a-z][a-z0-9-]{0,63}$/.test(entry.id)) throw new Error(`The ${name} id "${entry.id}" must be lowercase letters, digits and hyphens.`);
      if (list.some((existing) => existing.id === entry.id)) throw new Error(`Two entries of the ${name} slot use the id "${entry.id}".`);
      list = [...list, entry];
      sorted = null;
    },
    entries() {
      return sorted ??= list.map((entry, index) => ({ entry, index }))
        .sort((a, b) => (a.entry.order ?? 100) - (b.entry.order ?? 100) || a.index - b.index).map(({ entry }) => entry);
    },
    unregister(id) { list = list.filter((entry) => entry.id !== id); sorted = null; },
  };
}
