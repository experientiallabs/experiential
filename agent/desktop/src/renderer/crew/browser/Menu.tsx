import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode, type RefObject } from "react";
import { Check, Minus, MoreHorizontal, Plus } from "lucide-react";
import { PAGE_SIZES, ZOOM_LEVELS, type PanelState } from "../../../main/crew/browser/api.js";
import { useT } from "../locales/use-locale.js";
import { browserApi } from "./state.js";

export interface MenuActions {
  typeText(): void;
  typeSecret(): void;
  point(): void;
  importSignIn(): void;
  popOut: { open: boolean; toggle(): void };
  maximize: { open: boolean; toggle(): void };
  fullScreen(): void;
  reconnect(): void;
  restart(): void;
  exportSteps: (() => void) | null;
  setSize(size: PanelState["size"]): void;
}

/**
 * Places a popover under its button in window coordinates, so a scrolling panel never clips it:
 * right-aligned (menus) or left-aligned (the profile chooser), within the window.
 */
export function useAnchored(button: RefObject<HTMLElement | null>, open: boolean, align: "left" | "right"): CSSProperties {
  const [style, setStyle] = useState<CSSProperties>({ visibility: "hidden" });
  useLayoutEffect(() => {
    if (!open) return;
    const place = () => {
      const box = button.current?.getBoundingClientRect();
      if (!box) return;
      const top = box.bottom + 4;
      setStyle({ position: "fixed", top, maxHeight: Math.max(160, window.innerHeight - top - 12), ...(align === "right" ? { right: Math.max(8, window.innerWidth - box.right) } : { left: Math.max(8, box.left) }) });
    };
    place();
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    return () => { window.removeEventListener("resize", place); window.removeEventListener("scroll", place, true); };
  }, [open, align, button]);
  return style;
}

/** A popover menu: arrow keys move, Escape closes and returns focus to its button. */
export function Popover({ label, icon, children, className, disabled }: { label: string; icon: ReactNode; children: (close: () => void) => ReactNode; className?: string; disabled?: boolean }) {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const close = () => { setOpen(false); button.current?.focus(); };
  const placed = useAnchored(button, open, "right");
  useEffect(() => {
    if (!open) return;
    menu.current?.querySelector<HTMLElement>("[role^=menuitem]:not([disabled]),button:not([disabled]),input")?.focus();
    const outside = (event: PointerEvent) => { if (!menu.current?.contains(event.target as Node) && !button.current?.contains(event.target as Node)) setOpen(false); };
    const escape = (event: globalThis.KeyboardEvent) => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setOpen(false); button.current?.focus(); } };
    document.addEventListener("pointerdown", outside, true);
    document.addEventListener("keydown", escape, true);
    return () => { document.removeEventListener("pointerdown", outside, true); document.removeEventListener("keydown", escape, true); };
  }, [open]);
  const keys = (event: KeyboardEvent) => {
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); close(); return; }
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp" && event.key !== "Home" && event.key !== "End") return;
    const items = [...menu.current!.querySelectorAll<HTMLElement>("[role^=menuitem]:not([disabled])")];
    if (!items.length) return;
    event.preventDefault();
    const index = items.indexOf(document.activeElement as HTMLElement);
    const next = event.key === "Home" ? 0 : event.key === "End" ? items.length - 1 : (index + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
    items[next]!.focus();
  };
  return <span className={`bb-popover-anchor ${className ?? ""}`}>
    <button ref={button} type="button" className="icon-button" aria-label={label} title={label} aria-haspopup="menu" aria-expanded={open} disabled={disabled}
      onClick={() => setOpen(!open)} onKeyDown={(event) => { if (event.key === "ArrowDown") { event.preventDefault(); setOpen(true); } }}>{icon}</button>
    {open && <div ref={menu} className="bb-menu" style={placed} role="menu" aria-label={label} onKeyDown={keys}>{children(close)}</div>}
  </span>;
}

export function MenuItem({ children, onSelect, disabled, checked }: { children: ReactNode; onSelect: () => void; disabled?: boolean; checked?: boolean }) {
  return <button type="button" role={checked === undefined ? "menuitem" : "menuitemradio"} aria-checked={checked} disabled={disabled} onClick={onSelect}>
    {checked !== undefined && <span className="bb-menu-check" aria-hidden>{checked && <Check size={13} />}</span>}
    <span className="min-w-0 flex-1 truncate">{children}</span>
  </button>;
}

/** The browser's More menu: page size, zoom, typing, pointing, sign-ins, views and recovery. */
export function MoreMenu({ botId, state, holds, actions }: { botId: string; state: PanelState | null; holds: boolean; actions: MenuActions }) {
  const t = useT();
  const zoom = state?.zoom ?? 1;
  const levels = ZOOM_LEVELS as readonly number[];
  const index = levels.indexOf(zoom);
  const setZoom = (value: number | undefined) => { if (value !== undefined) void browserApi.setZoom(botId, value).catch(() => {}); };
  const running = state?.status === "running";
  return <Popover label={t("browser.menu.more")} icon={<MoreHorizontal size={15} />}>{(close) => {
    const run = (action: () => void) => () => { close(); action(); };
    return <>
      <div className="bb-menu-label" id={`bb-size-${botId}`}>{t("browser.menu.pageSize")}</div>
      <div role="group" aria-labelledby={`bb-size-${botId}`}>
        {PAGE_SIZES.map((size) => <MenuItem key={size.id} checked={(state?.size ?? "desktop") === size.id} disabled={!running} onSelect={run(() => actions.setSize(size.id))}>{t(`browser.menu.size.${size.id}`)}</MenuItem>)}
      </div>
      <div className="bb-menu-zoom" role="group" aria-label={t("browser.menu.zoom")}>
        <span className="flex-1">{t("browser.menu.zoom")}</span>
        <button type="button" role="menuitem" className="icon-button" aria-label={t("browser.menu.zoomOut")} disabled={!holds || index <= 0} onClick={() => setZoom(levels[index - 1])}><Minus size={13} /></button>
        <button type="button" role="menuitem" className="bb-zoom-value" aria-label={t("browser.menu.resetZoom")} title={holds ? t("browser.menu.resetTitle") : t("browser.menu.takeToZoom")} disabled={!holds || zoom === 1} onClick={() => setZoom(1)}>{Math.round(zoom * 100)}%</button>
        <button type="button" role="menuitem" className="icon-button" aria-label={t("browser.menu.zoomIn")} disabled={!holds || index >= levels.length - 1} onClick={() => setZoom(levels[index + 1])}><Plus size={13} /></button>
      </div>
      <hr />
      <MenuItem disabled={!running} onSelect={run(actions.typeText)}>{t("browser.menu.typeText")}</MenuItem>
      <MenuItem disabled={!running} onSelect={run(actions.typeSecret)}>{t("browser.menu.typeSecret")}</MenuItem>
      <MenuItem disabled={!running} onSelect={run(actions.point)}>{t("browser.menu.point")}</MenuItem>
      <MenuItem onSelect={run(actions.importSignIn)}>{t("browser.menu.import")}</MenuItem>
      <hr />
      <MenuItem onSelect={run(actions.popOut.toggle)}>{actions.popOut.open ? t("browser.menu.closeFloating") : t("browser.menu.popOut")}</MenuItem>
      <MenuItem onSelect={run(actions.maximize.toggle)}>{actions.maximize.open ? t("browser.live.restore") : t("browser.live.maximize")}</MenuItem>
      <MenuItem onSelect={run(actions.fullScreen)}>{t("browser.menu.fullScreen")}</MenuItem>
      <hr />
      <MenuItem onSelect={run(actions.reconnect)}>{t("browser.menu.reconnect")}</MenuItem>
      <MenuItem onSelect={run(actions.restart)}>{t("browser.menu.restart")}</MenuItem>
      {actions.exportSteps && <MenuItem onSelect={run(actions.exportSteps)}>{t("browser.menu.export")}</MenuItem>}
      <MenuItem onSelect={run(() => void browserApi.openFolder(botId))}>{t("browser.menu.downloads")}</MenuItem>
    </>;
  }}</Popover>;
}

/** A small modal with one field: typed text, or a password or code that never leaves the page. */
export function TypeDialog({ secret, close, send }: { secret: boolean; close: () => void; send: (text: string) => Promise<void> }) {
  const t = useT();
  const ref = useRef<HTMLDialogElement>(null);
  const [value, setValue] = useState("");
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (ref.current && !ref.current.open) ref.current.showModal(); }, []);
  async function submit() {
    if (!value) return;
    setBusy(true); setProblem("");
    try { await send(value); setValue(""); ref.current?.close(); } catch (error) { setProblem((error as Error).message); setBusy(false); }
  }
  const title = secret ? t("browser.type.secretTitle") : t("browser.type.title");
  return <dialog ref={ref} className="bb-dialog" aria-label={title} onClose={close}>
    <form method="dialog" onSubmit={(event) => { event.preventDefault(); void submit(); }}>
      <h2>{title}</h2>
      {secret ? <input className="bb-input" type="password" autoComplete="off" aria-label={t("browser.type.secretLabel")} autoFocus value={value} onChange={(event) => setValue(event.target.value)} />
        : <textarea className="bb-input" aria-label={t("browser.type.label")} placeholder={t("browser.type.placeholder")} rows={4} autoFocus value={value} onChange={(event) => setValue(event.target.value)} />}
      {secret && <p className="bb-note">{t("browser.type.secretNote")}</p>}
      {problem && <p role="alert" className="bb-problem">{problem}</p>}
      <div className="bb-dialog-actions">
        <button type="button" className="button" onClick={() => ref.current?.close()}>{t("common.cancel")}</button>
        <button type="submit" className="button primary" disabled={!value || busy}>{t("browser.type.submit")}</button>
      </div>
    </form>
  </dialog>;
}
