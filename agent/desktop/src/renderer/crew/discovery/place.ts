export interface Box { top: number; left: number; width: number; height: number }

/**
 * Where a hint goes beside its target: below when it fits, else above, else right, else left; always
 * inside the window. Null when no side fits without covering `avoid` (the target's neighbours, such
 * as the rows of the list it sits in): a hint that would hide what it points near does not show.
 */
export function hintPlace(target: Box, hint: { width: number; height: number }, window: { width: number; height: number },
  avoid: readonly Box[] = [], gap = 10): { top: number; left: number; side: "below" | "above" | "right" | "left" } | null {
  const margin = 12;
  const clampLeft = (left: number) => Math.min(Math.max(margin, left), Math.max(margin, window.width - hint.width - margin));
  const clampTop = (top: number) => Math.min(Math.max(margin, top), Math.max(margin, window.height - hint.height - margin));
  const candidates = [
    { side: "below" as const, top: target.top + target.height + gap, left: clampLeft(target.left), fits: target.top + target.height + gap + hint.height + margin <= window.height },
    { side: "above" as const, top: target.top - gap - hint.height, left: clampLeft(target.left), fits: target.top - gap - hint.height >= margin },
    { side: "right" as const, top: clampTop(target.top), left: target.left + target.width + gap, fits: target.left + target.width + gap + hint.width + margin <= window.width },
    { side: "left" as const, top: clampTop(target.top), left: target.left - gap - hint.width, fits: target.left - gap - hint.width >= margin },
  ];
  const overlaps = (top: number, left: number) => avoid.some((box) => left < box.left + box.width && left + hint.width > box.left && top < box.top + box.height && top + hint.height > box.top);
  const found = candidates.find((entry) => entry.fits && !overlaps(entry.top, entry.left));
  return found ? { top: found.top, left: found.left, side: found.side } : null;
}
