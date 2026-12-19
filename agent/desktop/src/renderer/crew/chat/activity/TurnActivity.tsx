import { ChevronRight } from "lucide-react";
import { crewAgentName, type CrewBot, type Turn } from "../../../../shared.js";
import { turnView } from "../../../events.js";
import { delegations } from "../../crew-events.js";
import { handoffQuestions, handoffUsage, teammatesBadge } from "./handoffs.js";
import { Handoff, Narration, PlanCard, StepList } from "./parts.js";
import { planView } from "./plan.js";
import { filesChanged, formatElapsed, narration, turnElapsed, turnSteps } from "./steps.js";
import { useT } from "../../locales/use-locale.js";
import { Card } from "../../../ui/index.js";

const NO_HIDDEN: ReadonlySet<string> = new Set();

/**
 * What a bot's turn did, above its reply: the plan, the tool steps (live while running, folded
 * under "Worked for" when done), hand-offs to teammates and its progress messages. The reply text
 * itself is the message row's (see `narration().reply`).
 */
export function TurnActivity({ turn, running, speaker, bots, queuedCount: _queuedCount, hiddenTools = NO_HIDDEN }: {
  turn: Turn; running: boolean; speaker: CrewBot | undefined; bots: CrewBot[]; queuedCount: number; hiddenTools?: ReadonlySet<string>;
}) {
  const t = useT();
  const view = turnView(turn.events);
  const name = speaker?.name ?? t("crew.thread.bot");
  const steps = turnSteps(turn.events, running, hiddenTools);
  // A feature that draws the subagent tool as its own cards (the rooms hand-off cards) replaces these.
  const handoffs = hiddenTools.has("subagent") ? [] : delegations(turn.events);
  const usage = handoffUsage(turn.events);
  const questions = handoffQuestions(turn.events);
  const { progress } = narration(turn.events);
  const plan = view.todos.length > 0 ? planView(view.todos, running, view.status) : null;
  const byAgent = new Map(bots.map((bot) => [crewAgentName(bot), bot]));
  const files = filesChanged(steps);
  const badge = teammatesBadge(handoffs.map((item) => item.status));
  const failed = steps.filter((step) => step.status === "failed").length;
  const elapsed = turnElapsed(turn.events);
  // Index each hand-off within its own call, so its usage section lines up with it.
  const seen = new Map<string, number>();
  if (!plan && steps.length === 0 && handoffs.length === 0 && progress.length === 0) return null;
  return <div className="crew-turn-activity">
    {plan && <PlanCard plan={plan} name={name} />}
    {steps.length > 0 && (running
      ? <Card padding="compact" className="crew-act-card" aria-label={t("crew.app.isWorking", { name })}>
        <header className="crew-act-head"><strong>{t("crew.thread.workingLabel")}</strong><span>· {t("chatui.activity.steps", { count: steps.length })}</span></header>
        <StepList steps={steps} running />
      </Card>
      : <Card as="details" padding="compact" className="crew-act-card crew-worked">
        <summary className="crew-act-head">
          <ChevronRight size={13} className="crew-step-chevron" aria-hidden="true" />
          {/* A turn under a second reads "Worked", never "Worked for 0s". */}
          <strong>{elapsed >= 1000 ? t("chatui.activity.workedFor", { time: formatElapsed(elapsed) }) : t("chatui.activity.worked")}</strong>
          <span>· {t("chatui.activity.steps", { count: steps.length })}</span>
          {files.length > 0 && <span title={files.join("\n")}>· {t("chatui.activity.filesChanged", { count: files.length })}</span>}
          {failed > 0 && <span className="crew-act-meta" data-tone="danger">{t("chatui.activity.failed", { count: failed })}</span>}
        </summary>
        <StepList steps={steps} running={false} />
      </Card>)}
    {badge && <p className="crew-act-badge">{badge}</p>}
    {handoffs.map((item, index) => {
      const position = seen.get(item.callId) ?? 0;
      seen.set(item.callId, position + 1);
      return <Handoff key={`${item.callId}-${index}`} item={item} teammate={byAgent.get(item.agent.toLowerCase())} running={running} usage={usage.get(item.callId)?.[position]}
        question={questions.get(item.callId)?.[position]} lead={name} />;
    })}
    <Narration progress={progress} />
  </div>;
}
