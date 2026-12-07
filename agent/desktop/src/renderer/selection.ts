import type { ConversationTarget, DesktopState } from "../shared.js";

export interface View { state: DesktopState; selection: ConversationTarget | null }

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
