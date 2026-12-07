import type { Conversation, ConversationTarget, DesktopState } from "../shared.js";

export interface View { state: DesktopState; selection: ConversationTarget | null }

/** Keep each visible fork directly under its source, newest siblings first. */
export function sidebarOrder(threads: Conversation[]): Conversation[] {
  const ids = new Set(threads.map((thread) => thread.id));
  const children = new Map<string, Conversation[]>();
  const pending: Conversation[] = [];
  for (const thread of threads.toReversed()) {
    const parent = thread.forkedFrom?.id;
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

/** Keep the selection on a visible conversation, preferring another thread in the same project. */
export function reconcileSelection(current: View, next: DesktopState): View {
  if (current.selection && typeof current.selection !== "string") return { state: next, selection: current.selection };
  const visible = next.conversations.filter((thread) => !thread.archived);
  const previous = current.state.conversations.find((thread) => thread.id === current.selection);
  const selected = visible.find((thread) => thread.id === current.selection)
    ?? visible.find((thread) => previous?.temporary ? thread.temporary : thread.workspace === previous?.workspace)
    ?? visible[0];
  return { state: next, selection: selected?.id ?? null };
}
