import { useLayoutEffect, useState, type RefObject } from "react";

/** Where a floating element sits relative to its anchor. */
export type Side = "below" | "above" | "right" | "left";
export type Align = "start" | "end";
export interface Rect { left: number; top: number; right: number; bottom: number }
export interface Placement { left: number; top: number; side: Side; maxHeight: number }

/** A point (a right click) or a rectangle (a button). */
export type Anchor = { x: number; y: number } | Rect;

export function anchorRect(anchor: Anchor): Rect {
  return "x" in anchor ? { left: anchor.x, right: anchor.x, top: anchor.y, bottom: anchor.y } : anchor;
}

const opposite: Record<Side, Side> = { below: "above", above: "below", right: "left", left: "right" };

/**
 * Places a floating box of `size` next to `anchor` inside `viewport`, in window coordinates for a
 * `position: fixed` element rendered in a portal, so no scroll container can clip it. Tries the asked
 * side, flips to the opposite side when that has more room, then clamps into the viewport with `margin`.
 * `maxHeight` is the room left on the chosen side, for a list that should scroll instead of overflow.
 */
export function place(anchor: Anchor, size: { width: number; height: number }, viewport: { width: number; height: number },
  options: { side?: Side; align?: Align; gap?: number; margin?: number } = {}): Placement {
  const { align = "start", gap = 4, margin = 8 } = options;
  const rect = anchorRect(anchor);
  const room: Record<Side, number> = {
    below: viewport.height - rect.bottom - gap - margin, above: rect.top - gap - margin,
    right: viewport.width - rect.right - gap - margin, left: rect.left - gap - margin,
  };
  let side = options.side ?? "below";
  const needed = side === "below" || side === "above" ? size.height : size.width;
  if (room[side] < needed && room[opposite[side]] > room[side]) side = opposite[side];
  const clamp = (value: number, extent: number, limit: number) => Math.max(margin, Math.min(value, limit - extent - margin));
  let left: number, top: number;
  if (side === "below" || side === "above") {
    top = side === "below" ? rect.bottom + gap : rect.top - gap - Math.min(size.height, room.above);
    left = clamp(align === "end" ? rect.right - size.width : rect.left, size.width, viewport.width);
    top = clamp(top, Math.min(size.height, room[side]), viewport.height);
  } else {
    left = side === "right" ? rect.right + gap : rect.left - gap - size.width;
    left = clamp(left, size.width, viewport.width);
    top = clamp(align === "end" ? rect.bottom - size.height : rect.top, size.height, viewport.height);
  }
  const maxHeight = Math.max(80, side === "below" || side === "above" ? room[side] : viewport.height - 2 * margin);
  return { left: Math.round(left), top: Math.round(top), side, maxHeight: Math.round(maxHeight) };
}

/**
 * Measures `floating` after layout and places it next to `anchor` (see `place`). Returns null until
 * measured; render the element off screen (`visibility: hidden`) until then so it never flashes.
 */
export function useFloatingPosition(floating: RefObject<HTMLElement | null>, anchor: Anchor | null,
  options: { side?: Side; align?: Align; gap?: number } = {}): Placement | null {
  const [placement, setPlacement] = useState<Placement | null>(null);
  const { side, align, gap } = options;
  useLayoutEffect(() => {
    const element = floating.current;
    if (!element || !anchor) { setPlacement(null); return; }
    const { width, height } = element.getBoundingClientRect();
    setPlacement(place(anchor, { width, height }, { width: window.innerWidth, height: window.innerHeight },
      { ...(side ? { side } : {}), ...(align ? { align } : {}), ...(gap !== undefined ? { gap } : {}) }));
  }, [floating, anchor, side, align, gap]);
  return placement;
}

/** The rectangle of an element, for anchoring a floating element to it. */
export function rectOf(element: Element): Rect {
  const { left, top, right, bottom } = element.getBoundingClientRect();
  return { left, top, right, bottom };
}

/**
 * Where a menu or popover is portalled: the topmost open modal dialog, else the body. A modal dialog
 * sits in the top layer and makes the rest of the page inert, so a floating surface portalled to the
 * body would be drawn under it and could not be clicked (a Select in Settings).
 */
export function floatingHost(doc: Document = document): HTMLElement {
  let modals: HTMLElement[] = [];
  try { modals = [...doc.querySelectorAll<HTMLElement>("dialog:modal")]; }
  catch { modals = [...doc.querySelectorAll<HTMLElement>("dialog[open]")]; }
  return modals.at(-1) ?? doc.body;
}
