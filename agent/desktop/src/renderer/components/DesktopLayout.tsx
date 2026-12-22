import { PanelLeftClose, PanelLeftOpen, PanelRightClose, PanelRightOpen } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type CSSProperties, type PointerEvent, type ReactElement, type ReactNode } from "react";
import { useT } from "../crew/locales/use-locale.js";
import { LAYOUT_DEFAULTS, saveLayout, savedLayout, useSidebarIcons } from "./sidebar-layout.js";

type Side = "left" | "right";
const panels = {
  // `name` is a locale key: the panel's name in the window's language (`classic.layout.*`).
  left: { id: "conversation-sidebar", name: "classic.layout.conversations", Close: PanelLeftClose, Open: PanelLeftOpen },
  right: { id: "workspace-panel", name: "classic.layout.workspace", Close: PanelRightClose, Open: PanelRightOpen },
};
const MIN_SIDEBAR = 180;
/** The sidebar's narrowest and widest full width; a drag below ICONS_BELOW turns it into its icon column (when the window has one). */
const MIN_LEFT = 240, MAX_LEFT = 480, ICONS_BELOW = 160, ICONS_WIDTH = 56;
/** How long a panel takes to slide in or out when its toggle is pressed (never while dragging its divider). */
const SLIDE_MS = 150;
const reducedMotion = () => typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const MIN_CHAT = 360;
const COLLAPSE_AT = 48;
// Below these window widths a panel starts hidden so the conversation keeps its room.
const AUTO_HIDE_BELOW = { left: 900, right: 1180 };

function subscribeToResize(notify: () => void) {
  window.addEventListener("resize", notify);
  return () => window.removeEventListener("resize", notify);
}
const viewportWidth = () => window.innerWidth;

function SidebarToggle({ side, open, toggle }: {
  side: Side; open: boolean; toggle: () => void;
}) {
  const t = useT();
  const { id, Close, Open } = panels[side];
  const Icon = open ? Close : Open;
  const label = t(`classic.layout.${open ? "hide" : "show"}.${side}`);
  return <button type="button" className={side === "right" ? "icon-button ms-auto shrink-0" : "icon-button shrink-0"} id={`${id}-toggle`}
    title={label} aria-label={label} aria-expanded={open} aria-controls={id} onClick={toggle}>
    <Icon aria-hidden="true" size={18} />
  </button>;
}

function SidebarDivider({ side, width, max, min = MIN_SIDEBAR, resize, collapse, icons, reset }: {
  side: Side; width: number; max: number; min?: number; resize: (width: number) => void; collapse: (restoreWidth: number) => void;
  /** The sidebar's icon column: a drag below ICONS_BELOW (or Home) turns it on, a drag out of it turns it off. */
  icons?: { on: boolean; set(on: boolean): void };
  /** Double-click: back to the default width. */
  reset?: () => void;
}) {
  const drag = useRef<{ pointer: number; x: number; width: number } | null>(null);
  // A right-to-left window puts the "left" sidebar on the right, so dragging away from it grows it the other way.
  const direction = (side === "left" ? 1 : -1) * (document.documentElement.dir === "rtl" ? -1 : 1);
  const t = useT();
  const { id, name } = panels[side];
  const clamp = (value: number) => Math.min(max, Math.max(min, value));
  function move(event: PointerEvent<HTMLDivElement>, finished: boolean) {
    const start = drag.current;
    if (start?.pointer !== event.pointerId) return;
    if (finished) drag.current = null;
    const next = Math.round(start.width + direction * (event.clientX - start.x));
    if (icons) {
      if (next < ICONS_BELOW) { if (!icons.on) icons.set(true); return; }
      if (icons.on) icons.set(false);
      const target = finished ? clamp(next) : Math.min(max, Math.max(ICONS_BELOW, next));
      if (target !== width) resize(target);
      return;
    }
    if (next <= COLLAPSE_AT) collapse(start.width);
    else {
      const target = finished ? clamp(next) : Math.min(max, next);
      if (target !== width) resize(target);
    }
  }
  return <div className="sidebar-divider" role="separator" tabIndex={0} aria-label={t(name)} aria-controls={id}
    aria-orientation="vertical" aria-valuemin={0} aria-valuemax={max} aria-valuenow={width} aria-valuetext={t("classic.layout.pixels", { width })}
    onPointerDown={(event) => {
      if (!event.isPrimary || event.button !== 0) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      drag.current = { pointer: event.pointerId, x: event.clientX, width };
    }}
    onPointerMove={(event) => move(event, false)}
    onPointerUp={(event) => move(event, true)}
    onPointerCancel={(event) => {
      const start = drag.current;
      if (start?.pointer === event.pointerId) resize(start.width);
    }}
    onLostPointerCapture={() => { drag.current = null; }}
    onDoubleClick={() => reset?.()}
    onKeyDown={(event) => {
      if (icons && event.key === "Home") icons.set(true);
      else if (icons?.on && (event.key === "End" || event.key === "ArrowLeft" || event.key === "ArrowRight" || event.key === "Enter")) icons.set(false);
      else if (event.key === "Home" || event.key === "Enter") collapse(width);
      else if (event.key === "End") resize(max);
      else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        const delta = (event.key === "ArrowRight" ? 16 : -16) * direction;
        if (delta < 0 && width <= min) { if (icons) icons.set(true); else collapse(width); }
        else resize(clamp(width + delta));
      } else return;
      event.preventDefault();
    }} />;
}

export function DesktopLayout({ navigation, iconNavigation, heading, notices, workspace, children, revealWorkspace, rightHeld }: {
  navigation: ReactNode; heading: ReactNode; notices: ReactNode;
  /** The sidebar as a column of icons (Crew's avatars); with it, narrowing the sidebar turns it into this instead of hiding it. */
  iconNavigation?: ReactNode;
  /** The right panel; null leaves it (and its toggle) out, such as when nothing is open to describe. */
  workspace: ReactElement | null; children: ReactNode;
  /** Bumping this number shows the right panel (a feature opened one of its tabs). */
  revealWorkspace?: number;
  /** Keeps the right panel closed until the person opens it or this turns false (Crew holds it until there is something to show). */
  rightHeld?: boolean;
}) {
  const t = useT();
  const [open, setOpen] = useState({ left: true, right: true });
  // A panel the person reopens in a narrow window stays open until they hide it again.
  const [pinned, setPinned] = useState({ left: false, right: false });
  // Each width as the person left it on this device (the sidebar between MIN_LEFT and MAX_LEFT).
  const [widths, setWidths] = useState(() => { const saved = savedLayout(); return { left: Math.min(MAX_LEFT, Math.max(MIN_LEFT, saved.left)), right: saved.right }; });
  useEffect(() => { saveLayout(widths); }, [widths.left, widths.right]);
  const [iconsOn, setIcons] = useSidebarIcons();
  const iconColumn = !!iconNavigation && iconsOn;
  const viewport = useSyncExternalStore(subscribeToResize, viewportWidth);
  const budget = Math.max(0, viewport - Math.min(MIN_CHAT, Math.floor(viewport / 2)));
  const shown = (side: Side) => open[side] && (viewport >= AUTO_HIDE_BELOW[side] || pinned[side]);
  const [released, setReleased] = useState(false);
  const held = !!rightHeld && !released;
  const visible = { left: shown("left"), right: workspace !== null && shown("right") && !held };
  const left = visible.left ? (iconColumn ? ICONS_WIDTH : widths.left) : 0;
  const right = visible.right ? widths.right : 0;
  // When both panels outgrow the window, share the space each can actually use.
  const leftWidth = Math.min(left, budget - Math.min(right, Math.floor(budget / 2)));
  const rightWidth = Math.min(right, budget - leftWidth);

  function resize(side: Side, width: number) {
    // The icon column has its own width; widths keep the full sidebar's.
    if (side === "left" && iconColumn) return;
    setWidths((current) => {
      if (current[side] === width) return current;
      return side === "left"
        ? { left: width, right: visible.right ? rightWidth : current.right }
        : { left: visible.left ? leftWidth : current.left, right: width };
    });
  }
  function collapse(side: Side, restoreWidth: number) {
    resize(side, restoreWidth);
    setOpen((current) => ({ ...current, [side]: false }));
    setPinned((current) => ({ ...current, [side]: false }));
    document.getElementById(`${panels[side].id}-toggle`)?.focus();
  }
  useEffect(() => {
    if (!revealWorkspace) return;
    setReleased(true);
    setOpen((current) => current.right ? current : { ...current, right: true });
    setPinned((current) => ({ ...current, right: current.right || viewport < AUTO_HIDE_BELOW.right }));
    // Only a new request reveals; a resize must not reopen a panel the person closed.
  }, [revealWorkspace]);
  // A toggled panel slides its width over SLIDE_MS (ease-out) with its content laid out at full width,
  // so nothing inside reflows; the chat column beside it just narrows or widens.
  const asides = { left: useRef<HTMLElement>(null), right: useRef<HTMLElement>(null) };
  const sliding = useRef<{ side: Side; width: number } | null>(null);
  function slide(element: HTMLElement, from: number, to: number, done?: () => void) {
    element.dataset.sliding = "";
    element.style.setProperty("--slide-width", `${Math.max(from, to)}px`);
    // Held at its end until React has hidden the panel, so a closing panel never flashes back to full width.
    const animation = element.animate([{ width: `${from}px` }, { width: `${to}px` }], { duration: SLIDE_MS, easing: "ease-out", fill: "forwards" });
    animation.onfinish = () => {
      done?.();
      requestAnimationFrame(() => { delete element.dataset.sliding; animation.cancel(); });
    };
  }
  useLayoutEffect(() => {
    const pending = sliding.current;
    sliding.current = null;
    const element = pending && asides[pending.side].current;
    if (element && !element.hidden) slide(element, 0, pending.width);
  });
  function toggle(side: Side) {
    const next = !visible[side];
    const apply = () => {
      if (side === "right" && next) setReleased(true);
      setOpen((current) => ({ ...current, [side]: next }));
      setPinned((current) => ({ ...current, [side]: next && viewport < AUTO_HIDE_BELOW[side] }));
    };
    const element = asides[side].current;
    const width = side === "left" ? leftWidth : rightWidth;
    if (!element || reducedMotion() || typeof element.animate !== "function") return apply();
    if (next) { sliding.current = { side, width: side === "left" ? widths.left : widths.right }; apply(); }
    else slide(element, width, 0, apply);
  }

  return <div className="app-layout">
    <aside ref={asides.left} id={panels.left.id} aria-label={t(panels.left.name)} className="sidebar" data-icons={iconColumn || undefined} hidden={!visible.left} style={{ width: leftWidth }}>
      {iconColumn ? iconNavigation : navigation}
    </aside>
    {visible.left && <SidebarDivider side="left" width={leftWidth} max={Math.min(budget - rightWidth, iconNavigation ? MAX_LEFT : Infinity)} min={iconNavigation ? MIN_LEFT : MIN_SIDEBAR}
      resize={(next) => resize("left", next)} collapse={(original) => collapse("left", original)}
      {...iconNavigation ? { icons: { on: iconsOn, set: setIcons } } : {}}
      reset={() => { setIcons(false); setWidths((current) => ({ ...current, left: LAYOUT_DEFAULTS.left })); }} />}
    <main className="flex min-w-0 flex-1 flex-col">
      <header className="flex h-14 shrink-0 items-center gap-3 border-b border-line px-7">
        <SidebarToggle side="left" open={visible.left} toggle={() => toggle("left")} />
        {heading}
        {workspace !== null && <SidebarToggle side="right" open={visible.right} toggle={() => toggle("right")} />}
      </header>
      {notices}
      <div className="flex min-h-0 flex-1">
        <div className="app-column flex min-w-0 flex-1 flex-col">{children}</div>
        {visible.right && <SidebarDivider side="right" width={rightWidth} max={budget - leftWidth}
          resize={(next) => resize("right", next)} collapse={(original) => collapse("right", original)} />}
        <aside ref={asides.right} id={panels.right.id} aria-label={t(panels.right.name)} className="workspace-panel" hidden={!visible.right}
          style={{ "--workspace-width": `${rightWidth}px` } as CSSProperties}>
          {workspace}
        </aside>
      </div>
    </main>
  </div>;
}
