import { useEffect, useId, useState } from "react";
import { ChevronDown } from "lucide-react";
import type { CrewBot, CrewChat, DesktopModel, RunEvent, Turn } from "../../../../shared.js";
import { BotAvatar } from "../../Avatar.js";
import { FirstReplyRescue } from "./FirstReplyRescue.js";
import { StateIcon } from "./parts.js";
import { waitingForFirstReply } from "./rescue.js";
import { count, currentStep, livePhrase, outputTail, turnSteps, type StepStatus } from "./steps.js";

const IDLE_PHRASES = ["Thinking it through", "Working on it", "Putting it together"];
const ROTATE_MS = 4000;
const NOW_STEPS = 5;
const STEP_STATE: Record<StepStatus, string> = { running: "In progress", completed: "Done", failed: "Failed", no_result: "Not finished" };

function useNow(intervalMs: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(timer);
  }, [intervalMs]);
  return now;
}

/** "last output 2 min ago" and "nothing new for 6 min", or null while output is fresh. */
export function liveness(lastTs: number | undefined, now: number): string | null {
  if (lastTs === undefined) return null;
  const minutes = Math.floor((now - lastTs) / 60_000);
  if (minutes >= 5) return `nothing new for ${minutes} min`;
  if (minutes >= 1) return `last output ${minutes} min ago`;
  return null;
}

/** The words of the queue line, or null for an empty queue. */
export function queueLine(queuedCount: number): string | null {
  if (queuedCount <= 0) return null;
  return queuedCount === 1 ? "Next: your request" : `Next: your request, then ${queuedCount - 1} more`;
}

/** The phrase for this moment: the current tool, else a rotating plain phrase. */
export function presencePhrase(events: readonly RunEvent[], tick: number): string {
  const step = currentStep(turnSteps(events, true));
  if (step) return livePhrase({ name: step.tool, args: step.args });
  if (events.at(-1)?.type === "text") return livePhrase(undefined, true);
  return tick === 0 ? livePhrase(undefined) : IDLE_PHRASES[tick % IDLE_PHRASES.length]!;
}

/**
 * Under the latest turn while its bot works: what it is doing now, and what waits next. With `chat`
 * and `models`, a turn with no first token after 45 s offers another model.
 */
export function PresenceLine({ turn, speaker, running, queuedCount, chat, models, report }: {
  turn: Turn; speaker: CrewBot | undefined; running: boolean; queuedCount: number; chat?: CrewChat; models?: DesktopModel[]; report?(problem: string): void;
}) {
  const [open, setOpen] = useState(false);
  const [patient, setPatient] = useState<string | null>(null);
  const now = useNow(running ? ROTATE_MS : 60_000);
  const [startedAt] = useState(now);
  const cardId = useId();
  if (!running) return null;
  const name = speaker?.name ?? "Bot";
  const steps = turnSteps(turn.events, true);
  const tick = Math.floor((now - startedAt) / ROTATE_MS);
  const phrase = presencePhrase(turn.events, tick);
  const live = liveness(turn.events.at(-1)?.ts, now);
  const latest = turn.events.findLast((event) => event.type === "tool_update" || (event.type === "tool_end" && event.output.trim() !== ""));
  const queue = queueLine(queuedCount);
  const rescue = chat && models && patient !== turn.id && waitingForFirstReply(turn.events, now);
  return <div className="crew-presence">
    <div className="crew-presence-row">
      {speaker ? <BotAvatar bot={speaker} size={22} state="working" /> : null}
      <button type="button" className="crew-presence-toggle" aria-expanded={open} aria-controls={cardId} onClick={() => setOpen(!open)}>
        <span className="crew-presence-phrase" aria-live="polite">{phrase}</span>
        {steps.length > 0 && <span className="crew-act-meta">{count(steps.length, "step")}</span>}
        {live && <span className="crew-act-meta">{live}</span>}
        <ChevronDown size={12} className="crew-presence-chevron" aria-hidden="true" />
      </button>
    </div>
    {rescue && <FirstReplyRescue turn={turn} chat={chat} botName={name} models={models} keepWaiting={() => setPatient(turn.id)} report={report} />}
    {queue && <p className="crew-presence-queue">{queue}</p>}
    {open && <section id={cardId} className="crew-act-card crew-now" aria-label={`What ${name} is doing`}>
      <header className="crew-act-head"><strong>What {name} is doing</strong></header>
      {steps.length === 0
        ? <p className="crew-now-empty">{phrase}</p>
        : <ol className="crew-plan">{steps.slice(-NOW_STEPS).map((step) => <li key={step.id} data-state={step.status}>
          <StateIcon state={step.status} spin />
          <span className="crew-plan-text">{step.label}</span>
          <span className="crew-act-meta">{STEP_STATE[step.status]}</span>
        </li>)}</ol>}
      {latest && (latest.type === "tool_update" || latest.type === "tool_end") && <div className="crew-now-output">
        <span className="crew-act-label">Latest output</span>
        <pre>{outputTail(latest.output, 600)}</pre>
      </div>}
    </section>}
  </div>;
}
