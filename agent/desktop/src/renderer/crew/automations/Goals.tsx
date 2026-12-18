/** Goals: "work until done" in a chat. The header strip, the turn strip and the list; the message box starts them (`composerGoals`). */
import { Target } from "lucide-react";
import type { Turn } from "../../../shared.js";
import { DEFAULT_GOAL_BUDGET, GOAL_LIMITS, type GoalBudget, type GoalRun } from "../../../main/crew/automations/types.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { chatName, goalOfTurn, goalProgress, goalStatusWord, problemText, sameChat } from "./logic.js";
import { act, api, closePage, openPage, useAutomations } from "./store.js";
import { LinkButton } from "./ui.js";

const BUDGET_FIELDS: { key: keyof GoalBudget; label: string }[] = [
  { key: "maxTurns", label: "automations.goals.turns" }, { key: "maxCredits", label: "automations.goals.credits" }, { key: "maxMinutes", label: "automations.goals.minutes" },
];
/** Clamps a budget to GOAL_LIMITS; empty or invalid fields take the default. */
export function boundedBudget(budget: GoalBudget): GoalBudget {
  const bound = (key: keyof GoalBudget) => {
    const value = Math.round(budget[key]);
    return Number.isFinite(value) && value >= 1 ? Math.min(GOAL_LIMITS[key], value) : DEFAULT_GOAL_BUDGET[key];
  };
  return { maxTurns: bound("maxTurns"), maxCredits: bound("maxCredits"), maxMinutes: bound("maxMinutes") };
}

/** The three budget fields, side by side. */
export function BudgetFields({ value, onChange }: { value: GoalBudget; onChange: (budget: GoalBudget) => void }) {
  const t = useT();
  return <fieldset className="crew-field"><legend className="mb-1.5">{t("automations.goals.stopAfterMost")}</legend>
    <div className="flex gap-3">{BUDGET_FIELDS.map(({ key, label }) =>
      <label key={key} className="flex min-w-0 flex-1 flex-col gap-1 font-normal text-muted">{t(label)}
        <input type="number" min={1} max={GOAL_LIMITS[key]} value={value[key]} onChange={(event) => onChange({ ...value, [key]: Number(event.target.value) })} />
      </label>)}</div>
  </fieldset>;
}

/** A-1153: the open chat's working goal, in the window header. */
export function GoalHeader({ view }: { view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const goal = view.selected ? snapshot?.goals.find((entry) => entry.status === "working" && sameChat(entry.chat, view.selected)) : undefined;
  if (!goal || !snapshot) return null;
  return <span className="flex min-w-0 max-w-[min(420px,40vw)] items-center gap-1.5 text-xs text-muted" aria-label={t("automations.goals.goal")}>
    <Target size={13} className="shrink-0 text-accent" aria-hidden="true" />
    <span className="truncate" title={goal.goal}>{t("automations.goals.workingOn")} <span className="text-ink-soft">{goal.goal}</span></span>
    <span className="shrink-0">· {t("automations.goals.turnShort", { turn: goal.turns, maxTurns: goal.budget.maxTurns })}</span>
    <LinkButton onClick={() => void act(() => api.stopGoal(goal.id)).catch((error) => view.report(problemText(error)))}>{t("autoChat.stop")}</LinkButton>
  </span>;
}

/**
 * C-221 / A-1152: on each turn of a goal, which turn it is. The first turn names the goal; the
 * newest carries the live budget and Stop while it works, and the outcome once it ends.
 */
export function GoalStrip({ turn, view }: { turn: Turn; view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const goal = snapshot ? goalOfTurn(snapshot.goals, turn.id) : undefined;
  if (!goal || !snapshot) return null;
  const index = goal.runIds.indexOf(turn.id);
  const first = index === 0, last = index === goal.runIds.length - 1;
  const from = goal.automationId ? snapshot.automations.find((entry) => entry.id === goal.automationId)?.name : undefined;
  const outcome = goal.status === "done" ? goal.progress : goal.detail ?? goal.progress;
  const stop = () => void act(() => api.stopGoal(goal.id)).catch((error) => view.report(problemText(error)));
  return <section aria-label={t("automations.goals.goal")} className={`mb-3 text-xs ${first || last ? "border-b border-line pb-2" : ""}`}>
    <div className="flex flex-wrap items-center gap-x-1.5 text-muted">
      <Target size={12} className="text-accent" aria-hidden="true" />
      <span className="font-medium text-ink-soft">{from ? t("automations.goals.from", { name: from }) : t("automations.goals.goal")}</span>
      <span>· {last ? goalProgress(goal, snapshot.now) : t("automations.goals.turnOf", { turn: index + 1, maxTurns: goal.budget.maxTurns })}</span>
      {last && (goal.status === "working" ? <LinkButton onClick={stop}>{t("autoChat.stop")}</LinkButton>
        : <span className={goal.status === "done" ? "text-ink-soft" : "text-danger"}>· {goalStatusWord(goal.status)}</span>)}
    </div>
    {first && <p className="mt-0.5 line-clamp-2 text-ink-soft" title={goal.goal}>{goal.goal}</p>}
    {last && goal.status !== "working" && outcome && <p className={`mt-1 ${goal.status === "done" ? "text-ink-soft" : "text-danger"}`}>{outcome}</p>}
  </section>;
}

/** A-1154..1156: goals, newest first: status, turns, credits against the budget. */
export function GoalList({ goals, view, now, timeZone, compact }: { goals: GoalRun[]; view: CrewView; now: number; timeZone: string; compact?: boolean }) {
  const t = useT();
  const sorted = [...goals].sort((a, b) => b.startedAt - a.startedAt);
  return <div className="flex flex-col">{sorted.map((goal) => <div key={goal.id} className="flex items-start gap-2 rounded-md px-1.5 py-1.5 text-xs hover:bg-hover">
    <button type="button" className="min-w-0 flex-1 text-start" onClick={() => { view.select(goal.chat); closePage(); }}>
      <span className="block truncate font-medium" title={goal.goal}>{goal.goal}</span>
      <span className="block text-[11px] text-muted">{compact ? "" : `${chatName(view.roster, goal.chat)} · `}{goalStatusWord(goal.status)} · {goalProgress(goal, now)} · {formatInstant(goal.startedAt, timeZone, now)}</span>
      {goal.status !== "working" && (goal.detail || goal.progress) && <span className={`line-clamp-2 block text-[11px] ${goal.status === "done" ? "text-ink-soft" : "text-danger"}`}>{goal.detail ?? goal.progress}</span>}
    </button>
    {goal.status === "working" && <LinkButton onClick={() => void act(() => api.stopGoal(goal.id)).catch((error) => view.report(problemText(error)))}>{t("autoChat.stop")}</LinkButton>}
    {goal.automationId && !compact && <LinkButton onClick={() => openPage({ panel: goal.automationId!, view: "list" })}>{t("automations.goals.routine")}</LinkButton>}
  </div>)}</div>;
}
