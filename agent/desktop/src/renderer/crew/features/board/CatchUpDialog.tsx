import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { boardApi, problemText, shortDate } from "./state.js";

/** "Catch up": what changed on the board since the person last looked, summarized by the helper model. */
export function CatchUpDialog({ close }: { close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [state, setState] = useState<{ summary: string; changes: number; since: number } | { problem: string } | null>(null);
  useEffect(() => {
    dialog.current?.showModal();
    let current = true;
    void boardApi.catchUp().then((result) => { if (current) setState(result); }, (error) => { if (current) setState({ problem: problemText(error) }); });
    return () => { current = false; };
  }, []);
  return <dialog ref={dialog} className="crew-dialog board-dialog" aria-label="Catch up" onClose={close}>
    <form method="dialog">
      <header><h2>Catch up</h2><button type="submit" className="icon-button ml-auto" aria-label="Close"><X size={16} /></button></header>
      <div className="crew-fields" aria-live="polite">
        {state === null ? <p className="text-[13px] text-muted">Reading what changed...</p>
          : "problem" in state ? <p role="alert" className="text-[13px] text-danger">{state.problem}</p>
          : <>
            <p className="board-meta-line">{state.since ? `Since ${shortDate(state.since)}, ${new Date(state.since).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" })}` : "Since the board started"}{state.changes ? ` · ${state.changes} ${state.changes === 1 ? "change" : "changes"}` : ""}</p>
            <p className="whitespace-pre-wrap text-[13px] leading-6">{state.summary}</p>
          </>}
      </div>
      <footer><button type="submit" className="button">Close</button></footer>
    </form>
  </dialog>;
}
