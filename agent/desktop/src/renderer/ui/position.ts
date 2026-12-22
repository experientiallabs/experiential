import { useLayoutEffect, useState, type RefObject } from "react";

/**
 * Where a floating element sits relative to its anchor. "right" and "left" are read as the inline end and
 * start: in a right-to-left window (the `rtl` option) "right" opens to the left, so a submenu always flies
 * out toward the end of the line. `align` is logical too: "start" lines up the left edges in LTR, the right
 * edges in RTL. The returned `side` is the physical side it landed on.
 */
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
  options: { side?: Side; align?: Align; gap?: number; margin?: number; rtl?: boolean } = {}): Placement {
  const { align = "start", gap = 4, margin = 8, rtl = false } = options;
  const rect = anchorRect(anchor);
  const room: Record<Side, number> = {
    below: viewport.height - rect.bottom - gap - margin, above: rect.top - gap - margin,
    right: viewport.width - rect.right - gap - margin, left: rect.left - gap - margin,
  };
  let side = options.side ?? "below";
  if (rtl && (side === "right" || side === "left")) side = opposite[side];
  const needed = side === "below" || side === "above" ? size.height : size.width;
  const point = rect.left === rect.right && rect.top === rect.bottom;
  // A menu at a point (a right click) that fits the window shifts up or left to stay whole rather than
  // scrolling or flipping: nothing under a point needs to stay visible.
  if (point && (side === "below" || side === "above") && room[side] < size.height && size.height <= viewport.height - 2 * margin) {
    const left = Math.max(margin, Math.min(rtl ? rect.left - size.width : rect.left, viewport.width - size.width - margin));
    const top = Math.max(margin, Math.min(rect.bottom + gap, viewport.height - size.height - margin));
    return { left: Math.round(left), top: Math.round(top), side, maxHeight: Math.round(viewport.height - 2 * margin) };
  }
  if (room[side] < needed && room[opposite[side]] > room[side]) side = opposite[side];
  const clamp = (value: number, extent: number, limit: number) => Math.max(margin, Math.min(value, limit - extent - margin));
  let left: number, top: number;
  if (side === "below" || side === "above") {
    top = side === "below" ? rect.bottom + gap : rect.top - gap - Math.min(size.height, room.above);
    // The inline end is the right edge in LTR, the left edge in RTL.
    left = clamp((align === "end") !== rtl ? rect.right - size.width : rect.left, size.width, viewport.width);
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
  options: { side?: Side; align?: Align; gap?: number; /** The tallest it may be; taller content scrolls. */ maxHeight?: number } = {}): Placement | null {
  const [placement, setPlacement] = useState<Placement | null>(null);
  const { side, align, gap, maxHeight: cap } = options;
  useLayoutEffect(() => {
    const element = floating.current;
    if (!element || !anchor) { setPlacement(null); return; }
    const { width, height: natural } = element.getBoundingClientRect();
    const height = cap ? Math.min(natural, cap) : natural;
    const placed = place(anchor, { width, height }, { width: window.innerWidth, height: window.innerHeight },
      { ...(side ? { side } : {}), ...(align ? { align } : {}), ...(gap !== undefined ? { gap } : {}), rtl: inlineSign(element) === -1 });
    setPlacement(cap ? { ...placed, maxHeight: Math.min(placed.maxHeight, cap) } : placed);
  }, [floating, anchor, side, align, gap, cap]);
  return placement;
}

/** The rectangle of an element, for anchoring a floating element to it. */
export function rectOf(element: Element): Rect {
  const { left, top, right, bottom } = element.getBoundingClientRect();
  return { left, top, right, bottom };
}

/**
 * Where a floating layer mounts: inside the open modal dialog that holds `opener` (a modal dialog
 * makes the rest of the page inert and sits in the top layer, so a layer in `body` would be hidden
 * behind it and unclickable), else `body`.
 */
export function floatingHost(opener: Element | null): HTMLElement {
  return (opener?.closest?.("dialog[open]") as HTMLElement | null) ?? document.body;
}

/** 1 in a left-to-right element, -1 in a right-to-left one: multiply a horizontal pixel delta by it to get an inline delta. */
export function inlineSign(element: Element): 1 | -1 {
  // The nearest `dir` decides (the window sets it on <html>; a portal in <body> inherits it).
  return element.closest("[dir]")?.getAttribute("dir")?.toLowerCase() === "rtl" ? -1 : 1;
}

/**
 * The step an arrow key takes through a row or grid of choices in reading order: 1 for ArrowDown and
 * the inline-end arrow (ArrowRight, or ArrowLeft in a right-to-left element), -1 for the other two, 0 for
 * any other key. `vertical: false` ignores ArrowUp/ArrowDown (a tab strip).
 */
export function arrowStep(event: { key: string; currentTarget: Element }, { vertical = true } = {}): 1 | -1 | 0 {
  if (event.key === "ArrowRight" || event.key === "ArrowLeft") return (event.key === "ArrowRight" ? 1 : -1) * inlineSign(event.currentTarget) as 1 | -1;
  if (!vertical) return 0;
  return event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0;
}
