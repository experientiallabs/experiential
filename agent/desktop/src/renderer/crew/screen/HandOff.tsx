import { useEffect, useState } from "react";
import { Hand } from "lucide-react";
import type { ComputerControlState } from "../../../main/crew/computer/api.js";
import { Button, StatusDot } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { computerApi, useComputer } from "./state.js";

type Request = ComputerControlState["handOffs"][number];

/** Whole minutes until `at`, at least one, refreshed every 15 seconds. */
function useMinutesLeft(at: number): number {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 15_000); return () => clearInterval(timer); }, []);
  return Math.max(1, Math.ceil((at - now) / 60_000));
}

/**
 * A bot's request to take the screen, docked above the message box in the approval card's frame:
 * "{name} needs you", the request in full, the minutes left, Not now / Take over, then I'm done, and
 * an optional note for the bot.
 */
function HandOffCard({ request, taken }: { request: Request; taken: boolean }) {
  const t = useT();
  const minutes = useMinutesLeft(request.expiresAt);
  const [noting, setNoting] = useState(false);
  const [note, setNote] = useState("");
  const answer = (done: boolean) => void (done ? computerApi.completeHandOff(request.id, note) : computerApi.declineHandOff(request.id, note)).catch(() => {});
  const title = t("computer.dock.needsYou", { name: request.botName });
  return <section className="ui-approval screen-dock" role="status" aria-label={title}>
    <div className="ui-approval-head">
      <span className="ui-approval-mark" aria-hidden="true"><Hand size={16} /></span>
      <h2>{title}</h2>
      <span className="ui-approval-position">{t("screen.handoff.minutes", { count: minutes })}</span>
    </div>
    <p className="ui-approval-line">{request.reason}</p>
    {request.kind === "check" && <p className="ui-approval-line"><StatusDot status="waiting">{t("screen.handoff.check")}</StatusDot></p>}
    {noting && <input className="screen-dock-note" aria-label={t("screen.handoff.note")} placeholder={t("screen.handoff.notePlaceholder", { name: request.botName })} value={note} maxLength={500} autoFocus
      onChange={(event) => setNote(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && taken) answer(true); }} />}
    <div className="ui-approval-actions">
      {!noting && <Button variant="ghost" size="sm" className="ui-approval-toggle" onClick={() => setNoting(true)}>{t("screen.handoff.addNote")}</Button>}
      <span className="ui-approval-spacer" />
      {taken ? <Button size="sm" variant="primary" onClick={() => answer(true)}>{t("screen.handoff.done")}</Button> : <>
        <Button size="sm" onClick={() => answer(false)}>{t("browser.notNow")}</Button>
        <Button size="sm" variant="primary" onClick={() => void computerApi.take()}>{t("screen.handoff.takeOver")}</Button>
      </>}
    </div>
  </section>;
}

/**
 * Above the message box, the one place the screen needs the person: a bot's hand-off request, or,
 * while the person holds the screen, one strip with Hand back.
 */
export function ScreenDock() {
  const t = useT();
  const { overview } = useComputer();
  const control = overview?.control;
  if (!control) return null;
  const request = control.handOffs[0];
  if (request) return <HandOffCard key={request.id} request={request} taken={control.taken} />;
  if (!control.taken) return null;
  return <div className="screen-dock-strip" role="status" aria-label={t("browser.screen.bar.label")}>
    <Hand size={14} aria-hidden="true" className="flex-none text-muted" />
    <span className="min-w-0 flex-1">{t("browser.screen.bar.taken")}</span>
    <Button size="sm" variant="primary" onClick={() => void computerApi.handBack()}>{t("browser.handBack")}</Button>
  </div>;
}
