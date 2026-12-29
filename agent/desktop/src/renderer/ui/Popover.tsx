import { useEffect, useRef, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { floatingHost, useFloatingPosition, type Align, type Anchor, type Side } from "./position.js";

/**
 * A floating surface next to an anchor (a hover card, a small form, a picker): rendered in a portal
 * with fixed coordinates from `place`, so a scrolling transcript or panel can never clip it, and
 * flipped to the side with room. 10px radius, the popover shadow. Escape and an outside press close it
 * unless `dismissible={false}` (a hover card that closes on pointer leave).
 */
export function Popover({ anchor, children, close, side = "below", align = "start", label, width, className, dismissible = true }: {
  anchor: Anchor; children: ReactNode; close(): void; side?: Side; align?: Align; label?: string; width?: number; className?: string; dismissible?: boolean;
}) {
  const box = useRef<HTMLDivElement>(null);
  const host = useRef(typeof document === "undefined" ? null : floatingHost(document.activeElement));
  const placement = useFloatingPosition(box, anchor, { side, align, gap: 6 });
  const closeRef = useRef(close);
  closeRef.current = close;
  useEffect(() => {
    if (!dismissible) return;
    const outside = (event: PointerEvent) => {
      const target = event.target as Element | null;
      if (!box.current?.contains(target) && !target?.closest?.("[data-ui-menu]")) closeRef.current();
    };
    const key = (event: KeyboardEvent) => { if (event.key === "Escape" && !event.defaultPrevented) { event.preventDefault(); closeRef.current(); } };
    window.addEventListener("pointerdown", outside, true);
    window.addEventListener("keydown", key);
    return () => { window.removeEventListener("pointerdown", outside, true); window.removeEventListener("keydown", key); };
  }, [dismissible]);
  return createPortal(<div ref={box} role="dialog" aria-label={label} className={["ui-popover", className].filter(Boolean).join(" ")} data-side={placement?.side}
    style={{ ...(width ? { width } : {}), ...(placement ? { left: placement.left, top: placement.top, maxHeight: placement.maxHeight } : { left: 0, top: 0, visibility: "hidden" }) }}>
    {children}
  </div>, host.current ?? document.body);
}
