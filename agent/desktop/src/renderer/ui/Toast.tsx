import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { X } from "lucide-react";
import { IconButton } from "./IconButton.js";
import { useUiText } from "./text.js";

/** How long a notice stays: the undo window. */
export const TOAST_MS = 6000;
/** At most this many at once; the oldest leaves first. */
export const TOAST_LIMIT = 3;

export interface ToastOptions {
  undo?(): void | Promise<unknown>; action?: { label: string; run(): void };
  /** A feature's own notice: a new toast with the same key replaces it, and `dismissKey` removes it. */
  key?: string;
}
export interface ToastItem extends ToastOptions { id: number; text: string }
/**
 * Where an app wants its toasts: centered on `center` (a viewport x), `bottom` px above the window's
 * bottom edge, at most `room` px wide (420 at most). Null keeps the default bottom-start place (or
 * a placement the app's own CSS sets, such as Crew's side pane).
 */
export interface ToastAnchor { center: number; bottom: number; room: number }
type Push = (text: string, options?: ToastOptions) => number;

const ToastContext = createContext<{ push: Push; dismiss(id: number): void; dismissKey(key: string): void } | null>(null);

/** Adds a toast to a list, keeping only the newest `TOAST_LIMIT`. */
export function addToast(current: readonly ToastItem[], next: ToastItem): ToastItem[] {
  const others = next.key === undefined ? current : current.filter((toast) => toast.key !== next.key);
  return [...others.slice(-(TOAST_LIMIT - 1)), next];
}

/**
 * The one transient notice ("Archived Nova. Undo"): bottom-start, above the composer (the palette opens
 * at the top, so they never meet), 340px at most, surface card with the popover shadow, 6 seconds,
 * paused while hovered or focused. With an `anchor` the stack centers where the app says (Crew: on the
 * chat column, above its message box, clear of the sidebar and panels), 420px at most. Wrap the app
 * once; call `useToast()` anywhere below it.
 */
export function ToastProvider({ children, anchor, watchAnchor }: {
  children: ReactNode; anchor?: () => ToastAnchor | null;
  /** Calls `update` whenever the anchor may have moved (a pane opened, a column resized); returns its unsubscribe. */
  watchAnchor?: (update: () => void) => () => void;
}) {
  const words = useUiText();
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const next = useRef(1);
  const timers = useRef(new Map<number, ReturnType<typeof setTimeout>>());
  const dismiss = useCallback((id: number) => {
    clearTimeout(timers.current.get(id));
    timers.current.delete(id);
    setToasts((current) => current.filter((toast) => toast.id !== id));
  }, []);
  /** Removes the toast of a key, leaving every other toast; its timer then finds nothing. */
  const dismissKey = useCallback((key: string) => {
    setToasts((current) => current.filter((toast) => toast.key !== key));
  }, []);
  const arm = useCallback((id: number) => {
    clearTimeout(timers.current.get(id));
    timers.current.set(id, setTimeout(() => dismiss(id), TOAST_MS));
  }, [dismiss]);
  const push = useCallback<Push>((text, options = {}) => {
    const id = next.current++;
    setToasts((current) => addToast(current, { id, text, ...options }));
    arm(id);
    return id;
  }, [arm]);
  useEffect(() => () => { for (const timer of timers.current.values()) clearTimeout(timer); }, []);
  const hold = (id: number) => clearTimeout(timers.current.get(id));
  // Under a modal dialog the page is inert and below the top layer: the stack then joins the top layer
  // (a manual popover, raised on each toast) so a toast pushed from the dialog shows and its Undo works.
  // Otherwise it stays in the page, under open menus and popovers.
  const stack = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const element = stack.current as (HTMLDivElement & { showPopover?(): void; hidePopover?(): void }) | null;
    if (!element?.showPopover || !element.hidePopover) return;
    try {
      if (element.matches(":popover-open")) element.hidePopover();
      if (toasts.length && document.querySelector("dialog[open]")) element.showPopover();
    } catch { /* no top layer here: the fixed stack still shows */ }
  }, [toasts]);
  // The app's anchor is read whenever the stack changes and while the window resizes with toasts up.
  const anchorRef = useRef(anchor);
  anchorRef.current = anchor;
  const shown = toasts.length > 0;
  useLayoutEffect(() => {
    const element = stack.current;
    if (!element || !shown) return;
    const place = () => {
      const at = anchorRef.current?.() ?? null;
      if (!at) { delete element.dataset.anchored; return; }
      element.dataset.anchored = "";
      element.style.setProperty("--ui-toast-x", `${Math.round(at.center)}px`);
      element.style.setProperty("--ui-toast-y", `${Math.round(at.bottom)}px`);
      element.style.setProperty("--ui-toast-room", `${Math.max(0, Math.round(at.room))}px`);
    };
    place();
    window.addEventListener("resize", place);
    const unwatch = watchAnchor?.(place);
    return () => { window.removeEventListener("resize", place); unwatch?.(); };
  }, [shown, toasts, watchAnchor]);
  return <ToastContext.Provider value={{ push, dismiss, dismissKey }}>
    {children}
    <div ref={stack} className="ui-toasts" aria-live="polite" popover="manual">
      {toasts.map((toast) => <div key={toast.id} role="status" className="ui-toast"
        onPointerEnter={() => hold(toast.id)} onPointerLeave={() => arm(toast.id)} onFocus={() => hold(toast.id)} onBlur={() => arm(toast.id)}>
        <span className="ui-toast-text">{toast.text}</span>
        {toast.undo && <button type="button" className="ui-toast-action" onClick={() => { dismiss(toast.id); void toast.undo!(); }}>{words.undo}</button>}
        {toast.action && <button type="button" className="ui-toast-action" onClick={() => { dismiss(toast.id); toast.action!.run(); }}>{toast.action.label}</button>}
        <IconButton label={words.dismiss} size={24} icon={<X size={14} />} onClick={() => dismiss(toast.id)} />
      </div>)}
    </div>
  </ToastContext.Provider>;
}

/** Shows a toast; returns its id for `dismiss`. Throws outside a ToastProvider so a missing provider fails loudly. */
export function useToast(): { push: Push; dismiss(id: number): void; dismissKey(key: string): void } {
  const context = useContext(ToastContext);
  if (!context) throw new Error("useToast needs a ToastProvider above it.");
  return context;
}
