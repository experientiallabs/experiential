import { useEffect } from "react";
import type { Turn } from "../../../../shared.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { inbox, unseenRun } from "./store.js";

/**
 * Tells the host which conversation is open, and keeps the first reply the person has not seen
 * (a run that ended while the chat was closed) until they leave the chat.
 */
export function UnseenBridge({ view }: { view: CrewView }) {
  const conversationId = view.conversationId;
  useEffect(() => {
    let current = true;
    unseenRun.set(null);
    void inbox.view(conversationId).then((runId) => {
      if (current && conversationId && runId) unseenRun.set({ conversationId, runId });
    }, () => {});
    return () => { current = false; };
  }, [conversationId]);
  return null;
}

/** "New", above the first unseen reply. Drawn by the run_start event renderer, placed by CSS above the reply. */
export function NewDivider({ turn, view }: { turn: Turn; view: CrewView }) {
  const t = useT();
  const mark = unseenRun.use();
  if (!mark || mark.conversationId !== view.conversationId || mark.runId !== turn.id) return null;
  return <div className="inbox-divider" role="separator" aria-label={t("inbox.newReplies")}><span>{t("inbox.new")}</span></div>;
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
