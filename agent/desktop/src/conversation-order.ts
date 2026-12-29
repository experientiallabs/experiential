import type { Conversation } from "./shared.js";

/** Honor manual positions and insert new forks directly below their visible source. */
export function sidebarOrder(threads: Conversation[]): Conversation[] {
  const ids = new Set(threads.map((thread) => thread.id));
  const children = new Map<string, Conversation[]>();
  const pending: Conversation[] = [];
  const byPosition = threads.toSorted((left, right) => (left.sidebarPosition ?? -1) - (right.sidebarPosition ?? -1));
  for (const thread of byPosition.reverse()) {
    const parent = thread.sidebarPosition === undefined ? thread.forkedFrom?.id : undefined;
    if (parent && ids.has(parent)) {
      const siblings = children.get(parent);
      if (siblings) siblings.push(thread);
      else children.set(parent, [thread]);
    } else pending.push(thread);
  }
  const ordered: Conversation[] = [];
  while (pending.length) {
    const thread = pending.pop()!;
    if (!ids.delete(thread.id)) continue;
    ordered.push(thread);
    for (const child of children.get(thread.id) ?? []) pending.push(child);
  }
  return ids.size ? [...ordered, ...threads.filter((thread) => ids.has(thread.id))] : ordered;
}
