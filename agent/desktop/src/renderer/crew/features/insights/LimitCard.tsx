import { useEffect, useState } from "react";
import type { CrewChat, RunEvent, Turn } from "../../../../shared.js";
import { chatApi } from "../../chat/useConversation.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { Button } from "../../../ui/index.js";
import { openSettings } from "../../../components/SettingsDialog.js";
import { formatMoment, formatPercent } from "./format.js";
import { classifyLimit, type LimitError } from "./limit.js";
import { allowanceFor, refreshUsage, useAccountUsage } from "./usage.js";

/** The model a chat answers on: the bot's, or the channel lead's. */
export function chatModels(view: CrewView): string[] {
  const model = view.bot?.model ?? view.roster.bots.find((bot) => bot.id === view.channel?.leadId)?.model;
  if (!model) return [];
  const resolved = view.state.models.find((entry) => entry.id === model)?.resolvesTo?.id;
  return resolved ? [model, resolved] : [model];
}

/** A run the gateway refused for credits or the plan's allowance: what the limit is, when it resets, and the way on. */
export function LimitCard({ event, view, turn }: { event: Extract<RunEvent, { type: "error" }>; view: CrewView; turn?: Turn }) {
  const limit = classifyLimit(event);
  return limit ? <LimitCardBody limit={limit} view={view} turn={turn} /> : null;
}

/** A plan allowance that resets within this long resumes its turn on its own; a longer wait is the person's call. */
export const AUTO_RESUME_MS = 12 * 3_600_000;
const RESUMED = "crew.limit.resumed";
const resumedTurns = (): string[] => { try { return JSON.parse(localStorage.getItem(RESUMED) ?? "[]") as string[]; } catch { return []; } };
function markResumed(id: string): void {
  try { localStorage.setItem(RESUMED, JSON.stringify([...resumedTurns().filter((entry) => entry !== id), id].slice(-50))); } catch { /* the resume still runs once in this window */ }
}

/**
 * The turn a plan limit stopped runs again on its own once the allowance resets, while this chat is
 * open: once per turn, never for a reset that already passed, and the person can turn it off.
 */
function useAutoResume(limit: LimitError, chat: CrewChat | null, turn: Turn | undefined): { at: number | null; cancel: () => void } {
  const [cancelled, setCancelled] = useState(false);
  const at = limit.kind === "plan" && limit.resetAt && chat && turn && !cancelled && !resumedTurns().includes(turn.id)
    && limit.resetAt > Date.now() && limit.resetAt - Date.now() <= AUTO_RESUME_MS ? limit.resetAt : null;
  useEffect(() => {
    if (at === null || !chat || !turn) return;
    // A moment after the reset, so the gateway's window has turned over.
    const timer = setTimeout(() => { markResumed(turn.id); void chatApi.regenerate(chat, turn.id).catch(() => {}); }, Math.max(0, at - Date.now()) + 1_500);
    return () => clearTimeout(timer);
  }, [at, chat?.kind, chat?.id, turn?.id]);
  return { at, cancel: () => setCancelled(true) };
}

function LimitCardBody({ limit, view, turn }: { limit: LimitError; view: CrewView; turn?: Turn }) {
  const t = useT();
  const usage = useAccountUsage();
  const [checking, setChecking] = useState(false);
  const [checked, setChecked] = useState<"clear" | "still" | null>(null);
  const [problem, setProblem] = useState(false);
  const resume = useAutoResume(limit, view.selected ?? null, turn);
  const allowance = allowanceFor(usage?.daily, chatModels(view));
  // The gateway said "credits" but the account still has some: a daily plan or a spending cap stopped
  // this. Say which, and never put a positive balance beside "Out of credits".
  const funded = limit.kind === "credits" && (usage?.balanceCredits ?? 0) > 0;
  const kind = funded ? (allowance && allowance.percent >= 100 ? "plan" : "cap") : limit.kind;
  const title = t(kind === "credits" ? "insights.limit.creditsTitle" : kind === "plan" ? "insights.limit.planTitle" : "insights.limit.capTitle");
  const figure = kind === "plan" && allowance ? t("insights.limit.allowance", { percent: formatPercent(allowance.percent) }) : null;
  const hint = t(kind === "credits" ? "insights.limit.creditsHint" : kind === "plan" ? "insights.limit.planHint" : "insights.limit.capHint");
  async function retry() {
    setChecking(true); setChecked(null);
    const next = await refreshUsage(true);
    setChecking(false);
    if (!next) { setChecked(null); return; }
    const still = limit.kind === "credits" ? (next.balanceCredits ?? 0) <= 0 : (allowanceFor(next.daily, chatModels(view))?.percent ?? 0) >= 100;
    setChecked(still ? "still" : "clear");
  }
  return <section className="insights-limit" role="status" aria-label={title}>
    <div className="insights-limit-copy">
      <strong>{title}</strong>
      <p>{[figure, limit.resetAt ? t("insights.limit.resets", { time: formatMoment(limit.resetAt) }) : null].filter(Boolean).join(" · ") || hint}</p>
      {resume.at !== null && <p className="insights-limit-check" role="status">{t("roster.limit.resumes", { time: formatMoment(resume.at) })}
        {" "}<button type="button" className="crew-settings-link" onClick={resume.cancel}>{t("roster.limit.dontResume")}</button></p>}
      {checked && <p className="insights-limit-check">{t(checked === "clear" ? "insights.limit.clear" : "insights.limit.still")}</p>}
      {problem && <p role="alert" className="insights-danger">{t("insights.limit.openFailed")}</p>}
    </div>
    <div className="insights-limit-actions">
      <Button size="sm" disabled={checking} onClick={() => void retry()}>{t(checking ? "insights.limit.checking" : "insights.limit.retry")}</Button>
      {/* A spending cap is lifted in Usage; credits are the way on only for a balance that ran out (or a plan's allowance). */}
      {kind === "cap" ? <Button size="sm" variant="primary" onClick={() => openSettings("crew-spending")}>{t("insights.limit.openUsage")}</Button>
        : <Button size="sm" variant="primary" onClick={() => { setProblem(false); void window.desktop.openCredits().catch(() => setProblem(true)); }}>{t("insights.limit.openCredits")}</Button>}
    </div>
  </section>;
}
