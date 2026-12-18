import { useEffect, useRef, type ReactNode } from "react";
import { ArrowLeft, X } from "lucide-react";
import { useT } from "../../locales/use-locale.js";

/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
export const messageOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/**
 * A sharing dialog in the shape of the Crew editors: a title bar, a scrolling body and a footer of
 * actions. `wide` is for the template gallery.
 */
export function ShareDialog({ title, close, back, wide, footer, children, label }: {
  title: string; close: () => void; back?: () => void; wide?: boolean; footer?: ReactNode; children: ReactNode; label?: string;
}) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { if (!dialog.current?.open) dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} className="crew-dialog share-dialog" data-wide={wide ? "" : undefined} aria-label={label ?? title} onClose={close}>
    <div className="share-frame">
      <header>
        {back && <button type="button" className="icon-button" aria-label={t("common.back")} onClick={back}><ArrowLeft size={16} /></button>}
        <h2>{title}</h2>
        <button type="button" className="icon-button ml-auto" aria-label={t("sharing.close")} onClick={() => dialog.current?.close()}><X size={16} /></button>
      </header>
      <div className="share-body">{children}</div>
      {footer && <footer>{footer}</footer>}
    </div>
  </dialog>;
}

/** A short status or problem line under a dialog's content. */
export function Problem({ text }: { text: string }) {
  return text ? <p role="alert" className="text-xs text-danger">{text}</p> : null;
}
