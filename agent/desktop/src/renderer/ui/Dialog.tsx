import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type FormEvent, type ReactNode, type RefObject } from "react";
import { X } from "lucide-react";
import { useBackdropClose } from "../components/dialog-backdrop.js";
import { IconButton } from "./IconButton.js";
import { useUiText } from "./text.js";

const FIELDS = "[autofocus], input:not([type=hidden]):not(:disabled), textarea:not(:disabled), select:not(:disabled), [contenteditable=true]";

/** The element a dialog focuses when it opens: the asked one, an autofocus or first field, else the body. Never the header close button. */
export function initialFocusTarget(body: HTMLElement | null, footer: HTMLElement | null): HTMLElement | null {
  return body?.querySelector<HTMLElement>(FIELDS) ?? footer?.querySelector<HTMLElement>("[autofocus]") ?? body;
}

/** Which edges of a scroll box have content past them, so the header and footer show a hairline only then. */
export function scrollEdges(box: { scrollTop: number; scrollHeight: number; clientHeight: number }): { top: boolean; bottom: boolean } {
  return { top: box.scrollTop > 0, bottom: box.scrollTop + box.clientHeight < box.scrollHeight - 1 };
}

/**
 * The one modal dialog. Header (title, close) and footer stay fixed; the body scrolls. Opens with focus
 * on the first field; Escape closes; a backdrop click closes unless `dirty` (unsaved input is never
 * thrown away by a stray click). With `onSubmit`, body and footer are a form and Enter submits.
 */
export function Dialog({ title, children, footer, onClose, onSubmit, dirty = false, width = "form", role = "dialog", initialFocus, closeLabel, className }: {
  title: ReactNode; children: ReactNode; footer?: ReactNode; onClose(): void; onSubmit?(event: FormEvent<HTMLFormElement>): void;
  dirty?: boolean; width?: "form" | "wide"; role?: "dialog" | "alertdialog"; initialFocus?: RefObject<HTMLElement | null>; closeLabel?: string; className?: string;
}) {
  const words = useUiText();
  const dialog = useRef<HTMLDialogElement>(null);
  const body = useRef<HTMLDivElement>(null);
  const foot = useRef<HTMLElement>(null);
  const [edges, setEdges] = useState({ top: false, bottom: false });
  const close = useRef(onClose);
  close.current = onClose;
  const backdrop = useBackdropClose(() => { if (!dirty) close.current(); });
  const measure = useCallback(() => { if (body.current) setEdges(scrollEdges(body.current)); }, []);

  useLayoutEffect(() => {
    const element = dialog.current;
    if (!element) return;
    // The control that opened the dialog gets focus back when it closes (Escape, Cancel, Save), if it is still there.
    const opener = document.activeElement instanceof HTMLElement && document.activeElement !== document.body ? document.activeElement : null;
    if (!element.open) element.showModal?.();
    // showModal focuses the first focusable element, which is the header close button: move to the first field.
    (initialFocus?.current ?? initialFocusTarget(body.current, foot.current))?.focus({ preventScroll: true });
    measure();
    return () => {
      if (element.open) element.close?.();
      const focused = document.activeElement;
      if (opener?.isConnected && (!focused || focused === document.body || element.contains(focused))) opener.focus({ preventScroll: true });
    };
  }, []);

  useEffect(() => {
    const element = body.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [measure]);

  const titleId = useId();
  const content = <>
    <div ref={body} className="ui-dialog-body" tabIndex={-1} onScroll={measure}>{children}</div>
    {footer && <footer ref={foot} className="ui-dialog-footer" data-edge={edges.bottom || undefined}>{footer}</footer>}
  </>;
  return <dialog ref={dialog} className={["ui-dialog", className].filter(Boolean).join(" ")} data-width={width} role={role} aria-labelledby={titleId}
    onCancel={(event) => { event.preventDefault(); close.current(); }} {...backdrop}>
    <header className="ui-dialog-header" data-edge={edges.top || undefined}>
      <h2 id={titleId}>{title}</h2>
      <IconButton label={closeLabel ?? words.close} icon={<X size={16} />} onClick={() => close.current()} />
    </header>
    {onSubmit
      ? <form className="ui-dialog-form" method="dialog" onSubmit={(event) => { event.preventDefault(); onSubmit(event); }}>{content}</form>
      : content}
  </dialog>;
}
