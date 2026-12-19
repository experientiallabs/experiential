import { useEffect } from "react";
import type { CrewView } from "../../slots/types.js";
import { inbox } from "./store.js";

/** Tells the host which conversation is open, so its replies count as read. The chat draws the "New" divider itself. */
export function UnseenBridge({ view }: { view: CrewView }) {
  const conversationId = view.conversationId;
  useEffect(() => { void inbox.view(conversationId).catch(() => {}); }, [conversationId]);
  return null;
}

/** How long after the first rows appear their unread dots count as already there, not as new replies. */
const SETTLE_MS = 1500;
const DOT = ".crew-unread";

/**
 * A sidebar row's unread dot appears when a reply lands in a chat that is not open. A new dot pulses
 * twice (inbox.css); dots already there when the window opened, and dots that already pulsed, stay still.
 */
export function UnreadPulse() {
  useEffect(() => {
    let settleUntil = 0;
    const settle = (dot: Element) => dot.setAttribute("data-inbox-settled", "");
    const scan = () => {
      const now = performance.now();
      if (!settleUntil && document.querySelector(".crew-row")) settleUntil = now + SETTLE_MS;
      if (!settleUntil || now < settleUntil) document.querySelectorAll(DOT).forEach(settle);
    };
    scan();
    const observer = new MutationObserver(scan);
    observer.observe(document.body, { childList: true, subtree: true });
    // A dot that finished pulsing stays still when its row moves (a reorder would restart it).
    const finished = (event: AnimationEvent) => {
      if (event.animationName === "inbox-unread-pulse" && event.target instanceof Element) settle(event.target);
    };
    document.addEventListener("animationend", finished);
    return () => { observer.disconnect(); document.removeEventListener("animationend", finished); };
  }, []);
  return null;
}
