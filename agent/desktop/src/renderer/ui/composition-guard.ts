/**
 * Escape while an input method is composing text (Japanese, Chinese, Korean, ...) belongs to the input
 * method: it cancels the composition. It must not also close the dialog the field is in (D-020). One
 * window listener per phase sees every dialog, so no dialog needs its own check: an Escape keydown
 * during composition reaches no handler, and the `cancel` a modal dialog fires for it is refused.
 */
const WINDOW_MS = 150;

export function installCompositionGuard(target: Window = window): () => void {
  let composing = false;
  let escapedAt = Number.NEGATIVE_INFINITY;
  const start = () => { composing = true; };
  const end = () => { composing = false; };
  const keydown = (event: KeyboardEvent) => {
    if (event.key !== "Escape" && event.keyCode !== 229) return;
    if (!(event.isComposing || composing)) return;
    escapedAt = performance.now();
    if (event.key === "Escape") event.stopImmediatePropagation();
  };
  const cancel = (event: Event) => {
    if (!(event.target instanceof HTMLDialogElement)) return;
    if (!composing && performance.now() - escapedAt > WINDOW_MS) return;
    event.preventDefault();
    event.stopImmediatePropagation();
  };
  target.addEventListener("compositionstart", start, true);
  target.addEventListener("compositionend", end, true);
  target.addEventListener("keydown", keydown, true);
  target.addEventListener("cancel", cancel, true);
  return () => {
    target.removeEventListener("compositionstart", start, true);
    target.removeEventListener("compositionend", end, true);
    target.removeEventListener("keydown", keydown, true);
    target.removeEventListener("cancel", cancel, true);
  };
}
