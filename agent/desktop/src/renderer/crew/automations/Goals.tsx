/** Goals: "work until done" in a chat. The starter, the header strip, the turn strip and the list. */
import { useEffect, useRef, useState } from "react";
import { Target } from "lucide-react";
import type { CrewChat, Turn } from "../../../shared.js";
import { DEFAULT_GOAL_BUDGET, GOAL_LIMITS, type GoalBudget, type GoalRun } from "../../../main/crew/automations/types.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import type { CrewView } from "../slots/types.js";
import { chatName, goalOfTurn, goalProgress, goalStatusWord, problemText, sameChat } from "./logic.js";
import { act, api, closePage, openPage, useAutomations } from "./store.js";
import { LinkButton } from "./ui.js";

const BUDGET_FIELDS: { key: keyof GoalBudget; label: string }[] = [
  { key: "maxTurns", label: "Turns" }, { key: "maxCredits", label: "Credits" }, { key: "maxMinutes", label: "Minutes" },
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
  return <fieldset className="crew-field"><legend className="mb-1.5">Stop after at most</legend>
    <div className="flex gap-3">{BUDGET_FIELDS.map(({ key, label }) =>
      <label key={key} className="flex min-w-0 flex-1 flex-col gap-1 font-normal text-muted">{label}
        <input type="number" min={1} max={GOAL_LIMITS[key]} value={value[key]} onChange={(event) => onChange({ ...value, [key]: Number(event.target.value) })} />
      </label>)}</div>
  </fieldset>;
}

/** A-1150: the composer's "Work until done" button and its popover. */
export function GoalStarter({ chat, view }: { chat: CrewChat; view: CrewView }) {
  const [open, setOpen] = useState(false);
  const [goal, setGoal] = useState("");
  const [budget, setBudget] = useState<GoalBudget>(DEFAULT_GOAL_BUDGET);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const box = useRef<HTMLDivElement>(null);
  const { snapshot } = useAutomations();
  const working = snapshot?.goals.find((entry) => entry.status === "working" && sameChat(entry.chat, chat));
  useEffect(() => {
    if (!open) return;
    const away = (event: MouseEvent) => { if (!box.current?.contains(event.target as Node)) setOpen(false); };
    const key = (event: KeyboardEvent) => { if (event.key === "Escape") { event.preventDefault(); setOpen(false); } };
    window.addEventListener("mousedown", away); window.addEventListener("keydown", key);
    return () => { window.removeEventListener("mousedown", away); window.removeEventListener("keydown", key); };
  }, [open]);
  async function submit() {
    if (!goal.trim() || busy) return;
    setBusy(true); setProblem("");
    try { await act(() => api.startGoal(chat, goal.trim(), boundedBudget(budget))); setOpen(false); setGoal(""); }
    catch (error) { setProblem(problemText(error)); } finally { setBusy(false); }
  }
  return <div ref={box} className="relative">
    <button type="button" className="icon-button" aria-label="Work until done" title={working ? "A goal is already working here" : "Work until done"} aria-haspopup="dialog" aria-expanded={open}
      disabled={!!working} onClick={() => setOpen(!open)}><Target size={14} /></button>
    {/* Not a form: the composer around it is one, and a nested submit would send the composer. */}
    {open && <div role="dialog" aria-label="Work until done"
      className="absolute bottom-full left-0 z-20 mb-2 flex w-[min(360px,calc(100vw-48px))] flex-col gap-3 rounded-[10px] border border-line-strong bg-surface p-4 shadow-[0_12px_38px_rgb(0_0_0/.12)]">
      <label className="crew-field">Work until done
        <textarea autoFocus required className="min-h-[72px]!" maxLength={2000} value={goal} placeholder={`What should ${chatName(view.roster, chat)} finish?`}
          onChange={(event) => setGoal(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void submit(); } }} />
      </label>
      <BudgetFields value={budget} onChange={setBudget} />
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      <div className="flex justify-end gap-2">
        <button type="button" className="button" onClick={() => setOpen(false)}>Cancel</button>
        <button type="button" className="button primary" disabled={busy || !goal.trim()} onClick={() => void submit()}>Start</button>
      </div>
    </div>}
  </div>;
}

/** A-1153: the open chat's working goal, in the window header. */
export function GoalHeader({ view }: { view: CrewView }) {
  const { snapshot } = useAutomations();
  const goal = view.selected ? snapshot?.goals.find((entry) => entry.status === "working" && sameChat(entry.chat, view.selected)) : undefined;
  if (!goal || !snapshot) return null;
  return <span className="flex min-w-0 max-w-[min(420px,40vw)] items-center gap-1.5 text-xs text-muted" aria-label="Goal">
    <Target size={13} className="shrink-0 text-accent" aria-hidden="true" />
    <span className="truncate" title={goal.goal}>Working on: <span className="text-ink-soft">{goal.goal}</span></span>
    <span className="shrink-0">· turn {goal.turns}/{goal.budget.maxTurns}</span>
    <LinkButton onClick={() => void act(() => api.stopGoal(goal.id)).catch((error) => view.report(problemText(error)))}>Stop</LinkButton>
  </span>;
}

/**
 * C-221 / A-1152: on each turn of a goal, which turn it is. The first turn names the goal; the
 * newest carries the live budget and Stop while it works, and the outcome once it ends.
 */
export function GoalStrip({ turn, view }: { turn: Turn; view: CrewView }) {
  const { snapshot } = useAutomations();
  const goal = snapshot ? goalOfTurn(snapshot.goals, turn.id) : undefined;
  if (!goal || !snapshot) return null;
  const index = goal.runIds.indexOf(turn.id);
  const first = index === 0, last = index === goal.runIds.length - 1;
  const from = goal.automationId ? snapshot.automations.find((entry) => entry.id === goal.automationId)?.name : undefined;
  const outcome = goal.status === "done" ? goal.progress : goal.detail ?? goal.progress;
  const stop = () => void act(() => api.stopGoal(goal.id)).catch((error) => view.report(problemText(error)));
  return <section aria-label="Goal" className={`mb-3 text-xs ${first || last ? "border-b border-line pb-2" : ""}`}>
    <div className="flex flex-wrap items-center gap-x-1.5 text-muted">
      <Target size={12} className="text-accent" aria-hidden="true" />
      <span className="font-medium text-ink-soft">Goal{from ? ` from ${from}` : ""}</span>
      <span>· {last ? goalProgress(goal, snapshot.now) : `turn ${index + 1} of ${goal.budget.maxTurns}`}</span>
      {last && (goal.status === "working" ? <LinkButton onClick={stop}>Stop</LinkButton>
        : <span className={goal.status === "done" ? "text-ink-soft" : "text-danger"}>· {goalStatusWord[goal.status]}</span>)}
    </div>
    {first && <p className="mt-0.5 line-clamp-2 text-ink-soft" title={goal.goal}>{goal.goal}</p>}
    {last && goal.status !== "working" && outcome && <p className={`mt-1 ${goal.status === "done" ? "text-ink-soft" : "text-danger"}`}>{outcome}</p>}
  </section>;
}

/** A-1154..1156: goals, newest first: status, turns, credits against the budget. */
export function GoalList({ goals, view, now, timeZone, compact }: { goals: GoalRun[]; view: CrewView; now: number; timeZone: string; compact?: boolean }) {
  const sorted = [...goals].sort((a, b) => b.startedAt - a.startedAt);
  return <div className="flex flex-col">{sorted.map((goal) => <div key={goal.id} className="flex items-start gap-2 rounded-md px-1.5 py-1.5 text-xs hover:bg-hover">
    <button type="button" className="min-w-0 flex-1 text-left" onClick={() => { view.select(goal.chat); closePage(); }}>
      <span className="block truncate font-medium" title={goal.goal}>{goal.goal}</span>
      <span className="block text-[11px] text-muted">{compact ? "" : `${chatName(view.roster, goal.chat)} · `}{goalStatusWord[goal.status]} · {goalProgress(goal, now)} · {formatInstant(goal.startedAt, timeZone, now)}</span>
      {goal.status !== "working" && (goal.detail || goal.progress) && <span className={`line-clamp-2 block text-[11px] ${goal.status === "done" ? "text-ink-soft" : "text-danger"}`}>{goal.detail ?? goal.progress}</span>}
    </button>
    {goal.status === "working" && <LinkButton onClick={() => void act(() => api.stopGoal(goal.id)).catch((error) => view.report(problemText(error)))}>Stop</LinkButton>}
    {goal.automationId && !compact && <LinkButton onClick={() => openPage({ panel: goal.automationId!, view: "list" })}>Routine</LinkButton>}
  </div>)}</div>;
}
