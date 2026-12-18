import { useRef } from "react";
import { Button } from "./Button.js";
import { Dialog } from "./Dialog.js";
import { useUiText } from "./text.js";

/** A question the app asks before an action: its own dialog, never the browser's. */
export interface ConfirmRequest { title: string; body?: string; action: string; danger?: boolean; cancel?: string }

/**
 * Confirms one action. The action button holds focus, so Enter confirms; Escape, Cancel, the close
 * button and a backdrop click all refuse. `answer` is called exactly once.
 */
export function ConfirmDialog({ request, answer }: { request: ConfirmRequest; answer(confirmed: boolean): void }) {
  const words = useUiText();
  const answered = useRef(false);
  const action = useRef<HTMLButtonElement>(null);
  const reply = (confirmed: boolean) => {
    if (answered.current) return;
    answered.current = true;
    answer(confirmed);
  };
  return <Dialog title={request.title} role="alertdialog" onClose={() => reply(false)} onSubmit={() => reply(true)} initialFocus={action} className="ui-confirm"
    footer={<>
      <Button onClick={() => reply(false)}>{request.cancel ?? words.cancel}</Button>
      <Button ref={action} type="submit" variant={request.danger ? "danger" : "primary"}>{request.action}</Button>
    </>}>
    {request.body && <p className="ui-confirm-body">{request.body}</p>}
  </Dialog>;
}
