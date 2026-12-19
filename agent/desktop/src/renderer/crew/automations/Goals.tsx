/** Goals: "work until done" in a chat. The header item, the goal group in the transcript and the list; the message box starts them (`composerGoals`). */
import { useSyncExternalStore } from "react";
import { ChevronDown } from "lucide-react";
import { Button } from "../../ui/index.js";
import type { Turn } from "../../../shared.js";
import { DEFAULT_GOAL_BUDGET, GOAL_LIMITS, type GoalBudget, type GoalRun } from "../../../main/crew/automations/types.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { chatName, creditsText, goalOfTurn, goalProgress, goalStatusWord, problemText, sameChat } from "./logic.js";
import { act, api, closePage, openPage, useAutomations } from "./store.js";
import { fieldClass, LinkButton } from "./ui.js";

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
  return <fieldset className="flex flex-col gap-1.5"><legend className="mb-1.5 text-xs font-medium text-ink-soft">{t("automations.goals.stopAfterMost")}</legend>
    <div className="flex gap-3">{BUDGET_FIELDS.map(({ key, label }) =>
      <label key={key} className="flex w-24 min-w-0 flex-col gap-1 text-xs text-muted">{t(label)}
        <input type="number" className={fieldClass} min={1} max={GOAL_LIMITS[key]} value={value[key]} onChange={(event) => onChange({ ...value, [key]: Number(event.target.value) })} />
      </label>)}</div>
  </fieldset>;
}

/** A-1153: the open chat's working goal, in the window header: one quiet item and Stop; the goal itself in the tooltip. */
export function GoalHeader({ view }: { view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const goal = view.selected ? snapshot?.goals.find((entry) => entry.status === "working" && sameChat(entry.chat, view.selected)) : undefined;
  if (!goal || !snapshot) return null;
  return <span className="flex shrink-0 items-center gap-2 text-xs text-muted">
    <span aria-label={t("automations.goals.goal")} title={goal.goal} className="whitespace-nowrap">
      {t("automations.goals.goal")} · {t("automations.goals.turnOf", { turn: goal.turns, maxTurns: goal.budget.maxTurns })}</span>
    <Button size="sm" onClick={() => void act(() => api.stopGoal(goal.id)).catch((error) => view.report(problemText(error)))}>{t("autoChat.stop")}</Button>
  </span>;
}

/** Goals whose turns are shown one by one; a goal's turns collapse into one line by default. */
const expanded = new Set<string>();
const expandedListeners = new Set<() => void>();
let expandedVersion = 0;
function toggleExpanded(id: string) {
  if (expanded.has(id)) expanded.delete(id); else expanded.add(id);
  expandedVersion += 1;
  for (const listener of expandedListeners) listener();
}
/** Whether a goal's turns are expanded (each turn shows its own line and request). */
export function useGoalExpanded(id: string | undefined): boolean {
  useSyncExternalStore((listener) => { expandedListeners.add(listener); return () => { expandedListeners.delete(listener); }; }, () => expandedVersion, () => expandedVersion);
  return !!id && expanded.has(id);
}

/**
 * C-221 / A-1152 (S9): a goal's turns read as one group. The first turn carries "Goal · 7 turns · 0.7
 * credits", Stop while it works, the goal and the outcome; the chevron shows each later turn's line.
 */
export function GoalStrip({ turn, view }: { turn: Turn; view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const goal = snapshot ? goalOfTurn(snapshot.goals, turn.id) : undefined;
  const open = useGoalExpanded(goal?.id);
  if (!goal || !snapshot) return null;
  const index = goal.runIds.indexOf(turn.id);
  if (index > 0) return open ? <p className="mb-2 text-xs text-muted">{t("automations.goals.goal")} · {t("automations.goals.turnOf", { turn: index + 1, maxTurns: goal.budget.maxTurns })}</p> : null;
  const from = goal.automationId ? snapshot.automations.find((entry) => entry.id === goal.automationId)?.name : undefined;
  const outcome = goal.status === "done" ? goal.progress : goal.detail ?? goal.progress;
  const stop = () => void act(() => api.stopGoal(goal.id)).catch((error) => view.report(problemText(error)));
  return <section aria-label={t("automations.goals.goal")} className="mb-3 border-b border-line pb-2 text-xs">
    <div className="flex flex-wrap items-center gap-x-1.5 text-muted">
      <button type="button" aria-expanded={open} onClick={() => toggleExpanded(goal.id)}
        className="-ms-1 flex items-center gap-1.5 rounded-control px-1 py-0.5 hover:bg-hover focus-visible:outline-2 focus-visible:outline-accent">
        <span className="font-medium text-ink-soft">{from ? t("automations.goals.from", { name: from }) : t("automations.goals.goal")}</span>
        <span>· {t("automations.goals.turnsCount", { count: goal.turns })} · {creditsText(goal.credits)}</span>
        <ChevronDown size={12} aria-hidden="true" className={`transition-transform ${open ? "rotate-180" : ""}`} />
      </button>
      {goal.status === "working" ? <LinkButton onClick={stop}>{t("autoChat.stop")}</LinkButton>
        : <span className={goal.status === "done" ? "text-ink-soft" : "text-danger"}>· {goalStatusWord(goal.status)}</span>}
    </div>
    <p className="mt-0.5 line-clamp-2 text-ink-soft" title={goal.goal}>{goal.goal}</p>
    {open && <p className="mt-0.5 text-muted">{goalProgress(goal, snapshot.now)}</p>}
    {goal.status !== "working" && outcome && <p className={`mt-1 ${goal.status === "done" ? "text-ink-soft" : "text-danger"}`}>{outcome}</p>}
  </section>;
}

/** A-1154..1156: goals, newest first: status, turns, credits against the budget. */
export function GoalList({ goals, view, now, timeZone, compact }: { goals: GoalRun[]; view: CrewView; now: number; timeZone: string; compact?: boolean }) {
  const t = useT();
  const sorted = [...goals].sort((a, b) => b.startedAt - a.startedAt);
  return <div className="flex flex-col">{sorted.map((goal) => <div key={goal.id} className="flex items-start gap-2 rounded-control px-1.5 py-1.5 text-xs hover:bg-hover">
    <button type="button" className="min-w-0 flex-1 text-start" onClick={() => { view.select(goal.chat); closePage(); }}>
      <span className="block truncate font-medium" title={goal.goal}>{goal.goal}</span>
      <span className="block text-meta text-muted">{compact ? "" : `${chatName(view.roster, goal.chat)} · `}{goalStatusWord(goal.status)} · {goalProgress(goal, now)} · {formatInstant(goal.startedAt, timeZone, now)}</span>
      {goal.status !== "working" && (goal.detail || goal.progress) && <span className={`line-clamp-2 block text-meta ${goal.status === "done" ? "text-ink-soft" : "text-danger"}`}>{goal.detail ?? goal.progress}</span>}
    </button>
    {goal.status === "working" && <LinkButton onClick={() => void act(() => api.stopGoal(goal.id)).catch((error) => view.report(problemText(error)))}>{t("autoChat.stop")}</LinkButton>}
    {goal.automationId && !compact && <LinkButton onClick={() => openPage({ panel: goal.automationId!, view: "list" })}>{t("automations.goals.routine")}</LinkButton>}
  </div>)}</div>;
}
