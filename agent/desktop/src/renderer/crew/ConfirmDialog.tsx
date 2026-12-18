import { useEffect, useRef } from "react";
import { useT } from "./locales/use-locale.js";

/** A question the app asks before an action: its own dialog, never the browser's. */
export interface ConfirmRequest { title: string; body?: string; action: string; danger?: boolean }

/** The app's confirm dialog. Enter confirms, Escape and Cancel refuse. */
export function ConfirmDialog({ request, answer }: { request: ConfirmRequest; answer: (confirmed: boolean) => void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const answered = useRef(false);
  const reply = (confirmed: boolean) => {
    if (answered.current) return;
    answered.current = true;
    answer(confirmed);
  };
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} className="crew-dialog crew-confirm" role="alertdialog" aria-label={request.title} onClose={() => reply(false)}>
    <form method="dialog" onSubmit={(event) => { event.preventDefault(); reply(true); dialog.current?.close(); }}>
      <div className="crew-fields">
        <h2 className="text-[15px] font-semibold tracking-[-0.02em]">{request.title}</h2>
        {request.body && <p className="text-[13px] leading-5 text-muted">{request.body}</p>}
      </div>
      <footer>
        <button type="button" className="button" onClick={() => dialog.current?.close()}>{t("common.cancel")}</button>
        <button type="submit" className={request.danger ? "button danger" : "button primary"} autoFocus>{request.action}</button>
      </footer>
    </form>
  </dialog>;
}
