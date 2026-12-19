/**
 * Where the window's toast stack goes while a side pane is open, from the boxes on screen. Toasts
 * never cover the pane: they center on the chat column when it is wide enough, else on the widest
 * stretch of the window outside the pane (and outside the workspace), compact if need be, and as a
 * last resort at the bottom of that stretch, above the message box.
 */
export interface Span { left: number; right: number }
export type ToastPlacement =
  | { kind: "column" | "free"; center: number; room: number }
  | { kind: "compact"; center: number; room: number }
  | { kind: "bottom"; center: number; room: number };

/** Room a toast needs to read well, and the least it can be made before it moves to the bottom. */
export const READABLE = 200;
export const COMPACT = 120;
/** Space kept clear on each side of the stack. */
const MARGIN = 16;

/** `outer` minus `cut`: the wider part left, or `outer` when they do not meet. */
function without(outer: Span, cut: Span | null): Span {
  if (!cut || cut.right <= outer.left || cut.left >= outer.right) return outer;
  const before = { left: outer.left, right: Math.max(outer.left, cut.left) };
  const after = { left: Math.min(outer.right, cut.right), right: outer.right };
  return before.right - before.left >= after.right - after.left ? before : after;
}

const widthOf = (span: Span) => span.right - span.left;
const centered = (span: Span) => Math.round((span.left + span.right) / 2);

export function toastPlacement(input: { viewport: number; column: Span; pane: Span; workspace: Span | null }): ToastPlacement {
  const { viewport, column, pane, workspace } = input;
  if (widthOf(column) - 2 * MARGIN >= READABLE) return { kind: "column", center: centered(column), room: widthOf(column) - 2 * MARGIN };
  const sides = [{ left: 0, right: pane.left }, { left: pane.right, right: viewport }].map((span) => without(span, workspace));
  const best = sides.reduce((a, b) => (widthOf(b) > widthOf(a) ? b : a));
  const room = Math.max(0, widthOf(best) - 2 * MARGIN);
  if (room >= READABLE) return { kind: "free", center: centered(best), room };
  if (room >= COMPACT) return { kind: "compact", center: centered(best), room };
  return { kind: "bottom", center: centered(best), room: Math.max(widthOf(best) - 8, 0) };
}

/** Publishes a placement as the CSS variables `.crew-toasts` reads (crew.css). */
export function applyToastPlacement(root: HTMLElement, placement: ToastPlacement): void {
  root.style.setProperty("--crew-toast-center", `${placement.center}px`);
  root.style.setProperty("--crew-toast-room", `${Math.round(placement.room)}px`);
  if (placement.kind === "bottom") { root.style.setProperty("--crew-toast-top", "auto"); root.style.setProperty("--crew-toast-bottom", "140px"); }
  else { root.style.removeProperty("--crew-toast-top"); root.style.removeProperty("--crew-toast-bottom"); }
  root.dataset.toastPlacement = placement.kind;
}

export function clearToastPlacement(root: HTMLElement): void {
  for (const name of ["--crew-toast-center", "--crew-toast-room", "--crew-toast-top", "--crew-toast-bottom"]) root.style.removeProperty(name);
  delete root.dataset.toastPlacement;
}
