import { PanelLeftClose, PanelLeftOpen, PanelRightClose, PanelRightOpen } from "lucide-react";
import { useEffect, useRef, useState, useSyncExternalStore, type CSSProperties, type PointerEvent, type ReactElement, type ReactNode } from "react";

type Side = "left" | "right";
const panels = {
  left: { id: "conversation-sidebar", name: "Conversations", Close: PanelLeftClose, Open: PanelLeftOpen },
  right: { id: "workspace-panel", name: "Workspace", Close: PanelRightClose, Open: PanelRightOpen },
};
const MIN_SIDEBAR = 180;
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
  const { id, name, Close, Open } = panels[side];
  const Icon = open ? Close : Open;
  const label = `${open ? "Hide" : "Show"} ${name.toLowerCase()}`;
  return <button type="button" className={side === "right" ? "icon-button ms-auto shrink-0" : "icon-button shrink-0"} id={`${id}-toggle`}
    title={label} aria-label={label} aria-expanded={open} aria-controls={id} onClick={toggle}>
    <Icon aria-hidden="true" size={18} />
  </button>;
}

function SidebarDivider({ side, width, max, resize, collapse }: {
  side: Side; width: number; max: number; resize: (width: number) => void; collapse: (restoreWidth: number) => void;
}) {
  const drag = useRef<{ pointer: number; x: number; width: number } | null>(null);
  // A right-to-left window puts the "left" sidebar on the right, so dragging away from it grows it the other way.
  const direction = (side === "left" ? 1 : -1) * (document.documentElement.dir === "rtl" ? -1 : 1);
  const { id, name } = panels[side];
  const clamp = (value: number) => Math.min(max, Math.max(MIN_SIDEBAR, value));
  function move(event: PointerEvent<HTMLDivElement>, finished: boolean) {
    const start = drag.current;
    if (start?.pointer !== event.pointerId) return;
    if (finished) drag.current = null;
    const next = Math.round(start.width + direction * (event.clientX - start.x));
    if (next <= COLLAPSE_AT) collapse(start.width);
    else {
      const target = finished ? clamp(next) : Math.min(max, next);
      if (target !== width) resize(target);
    }
  }
  return <div className="sidebar-divider" role="separator" tabIndex={0} aria-label={name} aria-controls={id}
    aria-orientation="vertical" aria-valuemin={0} aria-valuemax={max} aria-valuenow={width} aria-valuetext={`${width} pixels`}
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
    onKeyDown={(event) => {
      if (event.key === "Home" || event.key === "Enter") collapse(width);
      else if (event.key === "End") resize(max);
      else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        const delta = (event.key === "ArrowRight" ? 16 : -16) * direction;
        if (delta < 0 && width <= MIN_SIDEBAR) collapse(width);
        else resize(clamp(width + delta));
      } else return;
      event.preventDefault();
    }} />;
}

export function DesktopLayout({ navigation, heading, notices, workspace, children, revealWorkspace }: {
  navigation: ReactNode; heading: ReactNode; notices: ReactNode;
  /** The right panel; null leaves it (and its toggle) out, such as when nothing is open to describe. */
  workspace: ReactElement | null; children: ReactNode;
  /** Bumping this number shows the right panel (a feature opened one of its tabs). */
  revealWorkspace?: number;
}) {
  const [open, setOpen] = useState({ left: true, right: true });
  // A panel the person reopens in a narrow window stays open until they hide it again.
  const [pinned, setPinned] = useState({ left: false, right: false });
  const [widths, setWidths] = useState({ left: 240, right: 280 });
  const viewport = useSyncExternalStore(subscribeToResize, viewportWidth);
  const budget = Math.max(0, viewport - Math.min(MIN_CHAT, Math.floor(viewport / 2)));
  const shown = (side: Side) => open[side] && (viewport >= AUTO_HIDE_BELOW[side] || pinned[side]);
  const visible = { left: shown("left"), right: workspace !== null && shown("right") };
  const left = visible.left ? widths.left : 0;
  const right = visible.right ? widths.right : 0;
  // When both panels outgrow the window, share the space each can actually use.
  const leftWidth = Math.min(left, budget - Math.min(right, Math.floor(budget / 2)));
  const rightWidth = Math.min(right, budget - leftWidth);

  function resize(side: Side, width: number) {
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
    setOpen((current) => current.right ? current : { ...current, right: true });
    setPinned((current) => ({ ...current, right: current.right || viewport < AUTO_HIDE_BELOW.right }));
    // Only a new request reveals; a resize must not reopen a panel the person closed.
  }, [revealWorkspace]);
  function toggle(side: Side) {
    const next = !visible[side];
    setOpen((current) => ({ ...current, [side]: next }));
    setPinned((current) => ({ ...current, [side]: next && viewport < AUTO_HIDE_BELOW[side] }));
  }

  return <div className="app-layout">
    <aside id={panels.left.id} aria-label={panels.left.name} className="sidebar" hidden={!visible.left} style={{ width: leftWidth }}>
      {navigation}
    </aside>
    {visible.left && <SidebarDivider side="left" width={leftWidth} max={budget - rightWidth}
      resize={(next) => resize("left", next)} collapse={(original) => collapse("left", original)} />}
    <main className="flex min-w-0 flex-1 flex-col">
      <header className="flex h-14 shrink-0 items-center gap-3 border-b border-line px-7">
        <SidebarToggle side="left" open={visible.left} toggle={() => toggle("left")} />
        {heading}
        {workspace !== null && <SidebarToggle side="right" open={visible.right} toggle={() => toggle("right")} />}
      </header>
      {notices}
      <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">{children}</div>
        {visible.right && <SidebarDivider side="right" width={rightWidth} max={budget - leftWidth}
          resize={(next) => resize("right", next)} collapse={(original) => collapse("right", original)} />}
        <aside id={panels.right.id} aria-label={panels.right.name} className="workspace-panel" hidden={!visible.right}
          style={{ "--workspace-width": `${rightWidth}px` } as CSSProperties}>
          {workspace}
        </aside>
      </div>
    </main>
  </div>;
}
