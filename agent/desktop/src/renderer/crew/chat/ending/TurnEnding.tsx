import { useEffect, useRef, useState } from "react";
import { ChevronRight } from "lucide-react";
import type { DesktopModel, Turn } from "../../../../shared.js";
import { turnView } from "../../../events.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { turnEnding, type EndingInfo } from "./classify.js";
import { useT } from "../../locales/use-locale.js";

export { announcement, turnEnding, type EndingInfo, type EndingKind } from "./classify.js";

const clock = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });

function ModelChoices({ models, current, choose }: { models: DesktopModel[]; current: string; choose(model: string): void }) {
  const t = useT();
  const name = useModelName();
  const others = models.filter((model) => model.id !== current);
  if (others.length === 0) return <p className="crew-end-note">{t("chatui.rescue.noModels")}</p>;
  return <ul className="crew-end-models" aria-label={t("chatui.rescue.models")}>
    {others.map((model) => <li key={model.id}><button type="button" onClick={() => choose(model.id)}>{name(model.id)}</button></li>)}
  </ul>;
}

/** Schedules one retry at `at`; shows when it will run and a Cancel. */
function RetryAt({ at, retry }: { at: number; retry(): void }) {
  const t = useT();
  const [scheduled, setScheduled] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
  const label = clock.format(at);
  if (scheduled) {
    return <span className="crew-end-actions">
      <span className="crew-end-note" role="status">{t("chatui.end.tryingAt", { time: label })}</span>
      <button type="button" className="crew-end-button" onClick={() => { if (timer.current) clearTimeout(timer.current); timer.current = null; setScheduled(false); }}>{t("common.cancel")}</button>
    </span>;
  }
  return <button type="button" className="crew-end-button" onClick={() => {
    timer.current = setTimeout(() => { timer.current = null; setScheduled(false); retry(); }, Math.max(0, at - Date.now()));
    setScheduled(true);
  }}>{t("chatui.end.tryAt", { time: label })}</button>;
}

/**
 * The one calm row that says how a turn ended: stopped, failed (with a plain cause, "Details" and
 * the one fix that helps), partly done, or cut short. Nothing for a clean finish. Retry shows only
 * on the latest turn with nothing sent after it, so a conversation never shows two.
 */
export function TurnEnding({ turn, latest, laterMessages, speakerName, retry, switchModel, models, openCredits }: {
  turn: Turn; latest: boolean; laterMessages: boolean; speakerName: string; retry(): void; switchModel(model: string): void;
  models: DesktopModel[]; openCredits(): void;
}) {
  const t = useT();
  const modelName = useModelName();
  const [picking, setPicking] = useState(false);
  const ending: EndingInfo = turnEnding(turn);
  if (ending.kind === "none") return null;
  const model = turnView(turn.events).model;
  const cause = ending.cause.replaceAll("{name}", speakerName).replaceAll("{model}", model ? modelName(model) : t("chatui.end.thisModel"));
  const current = latest && !laterMessages;
  // An older failure is history: one quiet line, no controls.
  const tone = current ? ending.tone : "quiet";
  const showRetry = current && ending.retryable && ending.fix !== "retry_at";
  return <div className="crew-end" data-kind={ending.kind} data-tone={tone} role={tone === "danger" ? "alert" : undefined}>
    <p className="crew-end-line"><strong>{t("chatui.end.title", { title: ending.title })}</strong> {cause}</p>
    {ending.details && ending.details !== cause && <details className="crew-end-details">
      <summary><ChevronRight size={12} aria-hidden="true" className="crew-end-chevron" />{t("chatui.handoff.details")}</summary>
      <pre>{ending.details}</pre>
    </details>}
    {current && (showRetry || ending.fix) && <div className="crew-end-actions">
      {showRetry && <button type="button" className="crew-end-button" onClick={retry}>{t("queue.retry")}</button>}
      {ending.fix === "switch_model" && <button type="button" className="crew-end-button" aria-expanded={picking} onClick={() => setPicking(!picking)}>{t("chatui.rescue.switch")}</button>}
      {ending.fix === "credits" && <button type="button" className="crew-end-button" onClick={openCredits}>{t("chatui.end.openCredits")}</button>}
      {ending.fix === "retry_at" && ending.retryAt !== null && <RetryAt at={ending.retryAt} retry={retry} />}
    </div>}
    {current && picking && ending.fix === "switch_model" && <ModelChoices models={models} current={model} choose={(id) => { setPicking(false); switchModel(id); }} />}
  </div>;
}
