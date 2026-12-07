import type { DesktopState } from "../shared.js";

interface View { state: DesktopState; selectedId: string | null }

/** Keep the selection on a visible conversation, preferring another thread in the same project. */
export function reconcileSelection(current: View, next: DesktopState): View {
  const visible = next.conversations.filter((thread) => !thread.archived);
  const previous = current.state.conversations.find((thread) => thread.id === current.selectedId);
  const selected = visible.find((thread) => thread.id === current.selectedId)
    ?? visible.find((thread) => previous?.temporary ? thread.temporary : thread.workspace === previous?.workspace)
    ?? visible[0];
  return { state: next, selectedId: selected?.id ?? null };
}
