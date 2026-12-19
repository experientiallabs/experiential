import type { ToastAnchor } from "../ui/index.js";

/** Space kept between a toast and the message box (or the window's bottom edge when there is none). */
const GAP = 16;
/** Space kept clear on each side of the toast inside the column. */
const MARGIN = 16;

/**
 * Where Crew's toasts go: centered on the chat column (between the sidebar and the right panel),
 * 16px above its message box, so a toast never covers the sidebar's footer, a panel or the
 * composer. While a side pane is open its own placement (chat/toast-placement.ts) decides instead.
 */
export function crewToastAnchor(): ToastAnchor | null {
  if (document.documentElement.dataset.toastPlacement) return null;
  const column = document.querySelector<HTMLElement>(".app-column");
  if (!column) return null;
  const box = column.getBoundingClientRect();
  if (box.width <= 0) return null;
  const composer = column.querySelector<HTMLElement>(".crew-composer-wrap")?.getBoundingClientRect();
  const bottom = composer && composer.height > 0 ? window.innerHeight - composer.top + GAP : GAP + 8;
  return { center: box.left + box.width / 2, bottom, room: box.width - 2 * MARGIN };
}

/** Re-reads the anchor when the chat column changes size or a side pane takes over placement (or gives it back). */
export function watchCrewToastAnchor(update: () => void): () => void {
  const column = document.querySelector(".app-column");
  const resized = typeof ResizeObserver === "undefined" || !column ? null : new ResizeObserver(() => update());
  if (column) resized?.observe(column);
  const pane = new MutationObserver(update);
  pane.observe(document.documentElement, { attributes: true, attributeFilter: ["data-toast-placement"] });
  return () => { resized?.disconnect(); pane.disconnect(); };
}
