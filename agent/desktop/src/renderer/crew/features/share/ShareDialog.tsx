import type { ReactNode } from "react";
import { ArrowLeft } from "lucide-react";
import { Button, Dialog } from "../../../ui/index.js";
import { useT } from "../../locales/use-locale.js";

/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
export const messageOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/**
 * A sharing dialog: the shared Dialog (fixed title bar and footer, scrolling body) with an optional
 * Back step at the footer's start. `wide` is for the template gallery.
 */
export function ShareDialog({ title, close, back, wide, footer, children }: {
  title: string; close: () => void; back?: () => void; wide?: boolean; footer?: ReactNode; children: ReactNode;
}) {
  const t = useT();
  const foot = back || footer ? <>
    {back && <Button variant="ghost" className="me-auto" icon={<ArrowLeft size={14} />} onClick={back}>{t("common.back")}</Button>}
    {footer}
  </> : undefined;
  return <Dialog title={title} width={wide ? "wide" : "form"} onClose={close} closeLabel={t("sharing.close")} footer={foot} className="share-dialog">
    <div className="share-body">{children}</div>
  </Dialog>;
}

/** A short status or problem line under a dialog's content. */
export function Problem({ text }: { text: string }) {
  return text ? <p role="alert" className="text-xs text-danger">{text}</p> : null;
}
