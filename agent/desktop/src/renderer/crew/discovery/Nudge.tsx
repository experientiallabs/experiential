import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { Button, IconButton } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { hintPlace, type Box } from "./place.js";
import { markNudge, useDiscovery, type NudgeId } from "./store.js";

/** The one hint on screen at a time (module state: every Nudge shares it). */
let active: NudgeId | null = null;
const boxOf = (element: Element): Box => { const rect = element.getBoundingClientRect(); return { top: rect.top, left: rect.left, width: rect.width, height: rect.height }; };

/**
 * One short line beside the thing it is about, shown once, at the moment it helps (the call button
 * after a first reply, Tab after a first steer). Never modal and never takes focus; the close button
 * or Escape put it away. It does not show at all where it would cover `avoid` (the rows around its
 * target), and it never shows on an install that turns hints off (tests, managed installs).
 */
export function Nudge({ id, target, when, text, action, avoid }: {
  id: NudgeId; target: Element | null; when: boolean; text: string;
  action?: { label: string; run(): void }; avoid?: () => Element[];
}) {
  const t = useT();
  const discovery = useDiscovery();
  const own = useRef<HTMLDivElement>(null);
  const [place, setPlace] = useState<{ top: number; left: number } | null>(null);
  const [open, setOpen] = useState(false);
  const eligible = when && !!target && !!discovery && !discovery.hintsOff && !discovery.nudges[id] && (active === null || active === id);
  useEffect(() => {
    if (!eligible) return;
    // A beat after the target appears, so a closing dialog or a moving layout settles first.
    const timer = setTimeout(() => { if (!document.querySelector("dialog[open]") && (active === null || active === id)) { active = id; setOpen(true); } }, 500);
    return () => clearTimeout(timer);
  }, [eligible, id]);
  useLayoutEffect(() => {
    if (!open || !target || !own.current) return;
    const measure = () => {
      const size = own.current!.getBoundingClientRect();
      const found = hintPlace(boxOf(target), { width: size.width, height: size.height }, { width: window.innerWidth, height: window.innerHeight }, (avoid?.() ?? []).map(boxOf));
      setPlace(found && { top: found.top, left: found.left });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(target);
    // A panel opening beside the target changes what the hint must not cover: measure again when the chat column or the panel resizes.
    for (const element of document.querySelectorAll(".app-column, #workspace-panel")) observer.observe(element);
    window.addEventListener("resize", measure);
    return () => { observer.disconnect(); window.removeEventListener("resize", measure); };
  }, [open, target]);
  // Shown counts once it is actually on screen; it never comes back after that.
  useEffect(() => { if (open && place) markNudge(id, "shown"); }, [open, !!place, id]);
  const close = (mark: "closed" | "acted") => { setOpen(false); if (active === id) active = null; markNudge(id, mark); };
  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape" && place) close("closed"); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, place]);
  useEffect(() => () => { if (active === id) active = null; }, [id]);
  if (!open || !target?.isConnected) return null;
  return <div ref={own} className="crew-nudge" role="note" aria-label={t("discovery.tip")} data-nudge={id}
    style={place ? { top: place.top, left: place.left } : { visibility: "hidden", top: 0, left: 0 }}>
    <p>{text}</p>
    {action && <Button size="sm" onClick={() => { close("acted"); action.run(); }}>{action.label}</Button>}
    <IconButton size={24} label={t("discovery.closeTip")} icon={<X size={14} />} onClick={() => close("closed")} />
    <p className="sr-only" aria-live="polite">{place ? text : ""}</p>
  </div>;
}
