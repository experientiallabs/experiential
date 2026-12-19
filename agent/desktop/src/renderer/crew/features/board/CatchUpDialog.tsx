import { useEffect, useRef, useState } from "react";
import { Button, Dialog } from "../../../ui/index.js";
import { currentLocale, useT } from "../../locales/use-locale.js";
import { boardApi, problemText, shortDate } from "./state.js";

/** "Catch up": what changed on the board since the person last looked, summarized by the helper model. */
export function CatchUpDialog({ close }: { close: () => void }) {
  const t = useT();
  const closeButton = useRef<HTMLButtonElement>(null);
  const [state, setState] = useState<{ summary: string; changes: number; since: number } | { problem: string } | null>(null);
  useEffect(() => {
    let current = true;
    void boardApi.catchUp().then((result) => { if (current) setState(result); }, (error) => { if (current) setState({ problem: problemText(error) }); });
    return () => { current = false; };
  }, []);
  return <Dialog title={t("teams.board.catchUp")} onClose={close} className="board-catch-up" initialFocus={closeButton}
    footer={<Button ref={closeButton} onClick={close}>{t("crew.editor.close")}</Button>}>
    <div className="board-catch-up-body" aria-live="polite">
      {state === null ? <p className="text-muted">{t("teams.board.reading")}</p>
        : "problem" in state ? <p role="alert" className="text-danger">{state.problem}</p>
        : <>
          <p className="board-meta-line">{state.since ? t("teams.board.since", { date: shortDate(state.since), time: new Date(state.since).toLocaleTimeString(currentLocale(), { hour: "numeric", minute: "2-digit" }) }) : t("teams.board.sinceStart")}{state.changes ? ` · ${t("teams.board.changes", { count: state.changes })}` : ""}</p>
          <p className="whitespace-pre-wrap leading-6">{state.summary}</p>
        </>}
    </div>
  </Dialog>;
}
