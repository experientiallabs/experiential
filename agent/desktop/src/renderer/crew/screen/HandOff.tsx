import { useEffect, useState } from "react";
import { Hand } from "lucide-react";
import type { ComputerControlState } from "../../../main/crew/computer/api.js";
import { useT } from "../locales/use-locale.js";
import { useLivePreview } from "./ScreenView.js";
import { computerApi, screenOverlay } from "./state.js";

type Request = ComputerControlState["handOffs"][number];

/** Whole minutes until `at`, at least one, refreshed every 15 seconds. */
function useMinutesLeft(at: number): number {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 15_000); return () => clearInterval(timer); }, []);
  return Math.max(1, Math.ceil((at - now) / 60_000));
}

/**
 * A bot's request to take the screen: "{name} needs you: ...", a live preview, the minutes left,
 * a warning on human checks, Take over / Skip, then I'm done, and an optional note for the bot.
 */
export function HandOffBar({ request, taken }: { request: Request; taken: boolean }) {
  const t = useT();
  const live = useLivePreview(!taken);
  const minutes = useMinutesLeft(request.expiresAt);
  const [noting, setNoting] = useState(false);
  const [note, setNote] = useState("");
  const answer = (done: boolean) => void (done ? computerApi.completeHandOff(request.id, note) : computerApi.declineHandOff(request.id, note)).catch(() => {});
  return <div className="screen-control-bar screen-handoff" role="status" aria-label={t("screen.handoff.label")}>
    <div className="screen-handoff-main">
      {!taken && live.frame ? <button type="button" className="screen-handoff-preview" aria-label={t("screen.handoff.preview")} onClick={() => screenOverlay.open({ kind: "watch" })}>
        <img src={live.frame.dataUrl} alt="" /></button> : <Hand size={14} aria-hidden />}
      <span className="min-w-0 flex-1">
        <strong className="block truncate">{t("screen.handoff.needs", { name: request.botName, instruction: request.reason })}</strong>
        <span className="screen-handoff-meta">{t("screen.handoff.minutes", { count: minutes })}</span>
      </span>
    </div>
    {request.kind === "check" && <p className="screen-handoff-warn">{t("screen.handoff.check")}</p>}
    {noting && <input className="screen-handoff-note" aria-label={t("screen.handoff.note")} placeholder={t("screen.handoff.notePlaceholder", { name: request.botName })} value={note} maxLength={500} autoFocus
      onChange={(event) => setNote(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && taken) answer(true); }} />}
    <div className="screen-handoff-actions">
      {!noting && <button type="button" className="screen-handoff-link" onClick={() => setNoting(true)}>{t("screen.handoff.addNote")}</button>}
      <span className="flex-1" />
      {!taken && <>
        <button type="button" className="button" onClick={() => answer(false)}>{t("screen.handoff.skip")}</button>
        <button type="button" className="button primary" onClick={() => void computerApi.take()}>{t("screen.handoff.takeOver")}</button>
      </>}
      {taken && <button type="button" className="button primary" onClick={() => answer(true)}>{t("screen.handoff.done")}</button>}
    </div>
  </div>;
}
