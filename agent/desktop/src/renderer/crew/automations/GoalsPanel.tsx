/**
 * C-147: the chat's goals in one panel from the window header: each goal's status, when it started
 * and ended, its budget used, Jump to message, Stop, and Dismiss / Restore. Newest first, a few at a
 * time.
 */
import { useEffect, useState } from "react";
import { Target } from "lucide-react";
import type { GoalRun, GoalStatus } from "../../../main/crew/automations/types.js";
import { messageKey } from "../../../crew-chat-branches.js";
import { requestChat } from "../chat/commands-bus.js";
import { IconButton, Popover, rectOf, type Rect } from "../../ui/index.js";
import { currentLocale, useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { problemText, sameChat } from "./logic.js";
import { act, api, useAutomations } from "./store.js";
import { LinkButton } from "./ui.js";

/** Goals shown at first, and how many more each "Show earlier goals" adds. */
export const GOALS_PAGE = 5;
const statusKey: Record<GoalStatus, "autoChat.goalWorking" | "autoChat.goalDone" | "autoChat.goalStopped" | "autoChat.goalLimit" | "autoChat.goalFailed"> = {
  working: "autoChat.goalWorking", done: "autoChat.goalDone", stopped: "autoChat.goalStopped", limit: "autoChat.goalLimit", failed: "autoChat.goalFailed",
};
const when = (at: number) => new Intl.DateTimeFormat(currentLocale(), { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(at);
const credits = (value: number) => new Intl.NumberFormat(currentLocale(), { maximumFractionDigits: value < 10 ? 1 : 0 }).format(value);

/** The chat's goals, newest first, split into the shown and the dismissed. */
export function goalsOf(goals: readonly GoalRun[], chat: { kind: "bot" | "channel"; id: string }): { shown: GoalRun[]; dismissed: GoalRun[] } {
  const own = goals.filter((goal) => sameChat(goal.chat, chat)).sort((a, b) => b.startedAt - a.startedAt);
  return { shown: own.filter((goal) => !goal.dismissed), dismissed: own.filter((goal) => goal.dismissed) };
}

function GoalCard({ goal, view, close }: { goal: GoalRun; view: CrewView; close: () => void }) {
  const t = useT();
  const fail = (error: unknown) => view.report(problemText(error));
  const first = goal.runIds[0];
  const tone = goal.status === "done" ? "text-ink-soft" : goal.status === "working" ? "text-accent" : "text-danger";
  const outcome = goal.status === "working" ? goal.progress : goal.status === "done" ? goal.progress : goal.detail ?? goal.progress;
  return <li className="flex flex-col gap-1 border-t border-line py-2.5 text-xs first:border-t-0 first:pt-0" aria-label={goal.goal}>
    <span className="line-clamp-2 text-[13px] font-medium text-ink" title={goal.goal}>{goal.goal}</span>
    <span className="flex flex-wrap gap-x-1.5 text-muted">
      <span className={tone}>{t(statusKey[goal.status])}</span>
      <span>· {t("autoChat.goalStarted", { time: when(goal.startedAt) })}</span>
      {goal.endedAt && <span>· {t("autoChat.goalEnded", { time: when(goal.endedAt) })}</span>}
    </span>
    <span className="text-muted">{t("autoChat.goalUsed", { turns: goal.turns, maxTurns: goal.budget.maxTurns, credits: credits(goal.credits), maxCredits: goal.budget.maxCredits })}</span>
    {outcome && <span className={`line-clamp-2 ${goal.status === "done" || goal.status === "working" ? "text-ink-soft" : "text-danger"}`}>{outcome}</span>}
    <span className="-ms-1 flex flex-wrap gap-x-1">
      {first && <LinkButton tone="accent" onClick={() => { requestChat({ type: "reveal", key: messageKey(first, "user") }); close(); }}>{t("autoChat.jumpToMessage")}</LinkButton>}
      {goal.status === "working" && <LinkButton onClick={() => void act(() => api.stopGoal(goal.id)).catch(fail)}>{t("autoChat.stop")}</LinkButton>}
      <LinkButton onClick={() => void act(() => api.dismissGoal(goal.id, !goal.dismissed)).catch(fail)}>{goal.dismissed ? t("autoChat.restore") : t("autoChat.dismiss")}</LinkButton>
    </span>
  </li>;
}

/** The header's Goals button (an icon, no count), shown once the open chat has a goal, and its panel. */
export function GoalsButton({ view }: { view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const [anchor, setAnchor] = useState<Rect | null>(null);
  const [limit, setLimit] = useState(GOALS_PAGE);
  const [showDismissed, setShowDismissed] = useState(false);
  useEffect(() => { setAnchor(null); setLimit(GOALS_PAGE); setShowDismissed(false); }, [view.selected?.kind, view.selected?.id]);
  const chat = view.selected;
  if (!chat || !snapshot) return null;
  const { shown, dismissed } = goalsOf(snapshot.goals, chat);
  if (!shown.length && !dismissed.length) return null;
  const close = () => setAnchor(null);
  const list = showDismissed ? dismissed : shown.slice(0, limit);
  return <>
    <IconButton label={t("autoChat.goals")} icon={<Target size={16} />} aria-haspopup="dialog" aria-expanded={anchor !== null}
      onClick={(event) => setAnchor(anchor ? null : rectOf(event.currentTarget))} />
    {anchor && <Popover anchor={anchor} close={close} align="end" width={360} label={t("autoChat.goals")} className="gap-3 p-3">
      <span className="flex items-center justify-between text-xs">
        <span className="font-semibold text-ink">{showDismissed ? t("autoChat.dismissedGoals") : t("autoChat.goals")}</span>
        {(dismissed.length > 0 || showDismissed) && <LinkButton onClick={() => setShowDismissed(!showDismissed)}>{showDismissed ? t("autoChat.backToGoals") : t("autoChat.showDismissed", { count: dismissed.length })}</LinkButton>}
      </span>
      {list.length ? <ul className="flex flex-col">{list.map((goal) => <GoalCard key={goal.id} goal={goal} view={view} close={close} />)}</ul>
        : <p className="text-xs text-muted">{t("autoChat.noGoals")}</p>}
      {!showDismissed && shown.length > limit && <LinkButton onClick={() => setLimit(limit + GOALS_PAGE)}>{t("autoChat.showEarlierGoals")}</LinkButton>}
    </Popover>}
  </>;
}
