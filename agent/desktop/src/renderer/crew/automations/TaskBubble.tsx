/**
 * The user row of a turn an automation started: a task bubble that says where the work came from
 * (C-080 / C-081), or a note row for a follow-up or work picked up again (C-086).
 */
import { useState, type ReactNode } from "react";
import { History, Zap } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";
import { messageKey } from "../../../crew-chat-branches.js";
import { runPromptView } from "./chat-model.js";
import { useGoalExpanded } from "./Goals.js";
import { goalOfTurn, withoutFence } from "./logic.js";
import { api, useAutomations } from "./store.js";
import { CardLink } from "../chat/cards/CardLink.js";

/** Text inside the bubble: no inner box, a hairline above it. */
const quietBlock = "whitespace-pre-wrap break-words border-t border-line pt-2 text-start text-xs leading-5 text-ink-soft";
/** A standalone quiet card (the note row's instructions, a goal turn's request). */
const quietCard = "whitespace-pre-wrap break-words rounded-surface bg-surface-subtle px-3 py-2 text-start text-xs leading-5 text-ink-soft";

/** "View event payload": loads the event a webhook or app-event run started from, on first open. */
function PayloadDisclosure({ runId }: { runId: string }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [payload, setPayload] = useState<string | null | undefined>(undefined);
  const toggle = () => {
    setOpen(!open);
    if (payload === undefined) void api.payload(runId).then(setPayload, () => setPayload(null));
  };
  return <>
    <CardLink onClick={toggle}><span aria-expanded={open}>{open ? t("autoChat.hidePayload") : t("autoChat.viewPayload")}</span></CardLink>
    {open && <pre aria-label={t("autoChat.eventPayload")} className={`${quietBlock} order-last w-full max-h-[320px] overflow-auto font-mono text-meta`}>
      {payload === undefined ? t("autoChat.loading") : (payload === null ? t("autoChat.noPayload") : withoutFence(payload))}</pre>}
  </>;
}

/** C-080 / C-081 / A-1100: draws the request an automation sent; other turns keep their bubble. */
export function RunPrompt({ turn, prompt, bubble }: { turn: Turn; prompt: string; bubble: ReactNode }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const [full, setFull] = useState(false);
  const shown = snapshot ? runPromptView(snapshot, turn.id, prompt) : null;
  const goalOpen = useGoalExpanded(snapshot ? goalOfTurn(snapshot.goals, turn.id)?.id : undefined);
  if (!shown) return bubble;
  // A note row above the turn (AutomationNote) stands for it.
  if (shown.kind === "note") return null;
  if (shown.kind === "goal-turn") {
    // A goal's later turns are one collapsed group (GoalStrip); expanded, each shows its request here.
    if (!goalOpen) return null;
    return <details data-message={messageKey(turn.id, "user")} className="group ms-auto max-w-[560px] text-xs text-muted" aria-label={t("autoChat.automationRequest")}>
      <summary className="flex cursor-pointer list-none items-center justify-end gap-1.5 hover:text-ink-soft"><Zap size={12} aria-hidden="true" />{t("autoChat.goalTurn", { turn: shown.turn })}</summary>
      <p className={`mt-2 ${quietCard}`}>{prompt}</p>
    </details>;
  }
  const label = shown.key === "autoChat.taskFrom" ? t(shown.key, { source: shown.source }) : shown.key === "autoChat.routine" ? t(shown.key, { name: shown.source }) : t(shown.key);
  // data-message: "Jump to message" (Goals panel, pins) finds this request as it finds a plain bubble.
  return <section aria-label={label} data-message={messageKey(turn.id, "user")} className="ms-auto flex w-fit min-w-[200px] max-w-[min(560px,85%)] flex-col gap-1.5 rounded-surface bg-surface-subtle px-3.5 py-2.5">
    <span className="flex items-center gap-1.5 text-xs text-muted">
      <Zap size={12} className="shrink-0 text-accent" aria-hidden="true" /><span className="font-medium text-ink-soft">{label}</span>
      {shown.key === "autoChat.webhookTask" || shown.key === "autoChat.taskFrom" ? <span className="truncate">· {shown.source}</span> : null}
    </span>
    <p className="line-clamp-4 whitespace-pre-wrap break-words text-sm leading-5 text-ink">{shown.body}</p>
    <span className="flex flex-wrap items-center gap-x-2 gap-y-1.5 -ms-1">
      <CardLink onClick={() => setFull(!full)}><span aria-expanded={full}>{full ? t("autoChat.hideRequest") : t("autoChat.showRequest")}</span></CardLink>
      {shown.payload && <PayloadDisclosure runId={snapshotRunId(snapshot!, turn.id)} />}
      {full && <p className={`${quietBlock} order-last w-full`}>{prompt}</p>}
    </span>
  </section>;
}
const snapshotRunId = (snapshot: NonNullable<ReturnType<typeof useAutomations>["snapshot"]>, turnId: string) => snapshot.runs.find((entry) => entry.runId === turnId)!.id;

/**
 * C-086: above a turn an automation started without a new request (a wait's or check-back's
 * follow-up, work picked up again after a restart), one note row; its instructions open on demand.
 * `RunPrompt` leaves the bubble out for these turns.
 */
export function AutomationNote({ turn }: { turn: Turn }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const [open, setOpen] = useState(false);
  const prompt = promptText(turn);
  const shown = snapshot ? runPromptView(snapshot, turn.id, prompt) : null;
  if (shown?.kind !== "note") return null;
  const text = shown.key === "autoChat.followingUpWait" || shown.key === "autoChat.checkingBack" ? t(shown.key, { label: shown.label }) : t(shown.key);
  return <div role="note" aria-label={t("autoChat.automationNote")} className="flex flex-col items-center gap-1.5 text-xs text-muted">
    <span className="flex max-w-full items-center gap-1.5">
      <History size={12} className="shrink-0" aria-hidden="true" /><span className="truncate">{text}</span>
      {prompt && <CardLink onClick={() => setOpen(!open)}><span aria-expanded={open}>{open ? t("autoChat.hideInstructions") : t("autoChat.showInstructions")}</span></CardLink>}
    </span>
    {open && <p className={`${quietCard} max-w-[560px]`}>{prompt}</p>}
  </div>;
}
function promptText(turn: Turn): string {
  for (const event of turn.events) if (event.type === "run_start") return event.prompt;
  return "";
}
