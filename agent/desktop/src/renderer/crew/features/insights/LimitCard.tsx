import { useState } from "react";
import type { RunEvent } from "../../../../shared.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { formatCredits } from "../shell/api.js";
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
export function LimitCard({ event, view }: { event: Extract<RunEvent, { type: "error" }>; view: CrewView }) {
  const limit = classifyLimit(event);
  return limit ? <LimitCardBody limit={limit} view={view} /> : null;
}

function LimitCardBody({ limit, view }: { limit: LimitError; view: CrewView }) {
  const t = useT();
  const usage = useAccountUsage();
  const [checking, setChecking] = useState(false);
  const [checked, setChecked] = useState<"clear" | "still" | null>(null);
  const [problem, setProblem] = useState(false);
  const allowance = allowanceFor(usage?.daily, chatModels(view));
  const figure = limit.kind === "credits"
    ? usage?.balanceCredits != null ? t("insights.limit.balance", { credits: formatCredits(Math.max(0, usage.balanceCredits)) }) : null
    : allowance ? t("insights.limit.allowance", { percent: formatPercent(allowance.percent) }) : null;
  async function retry() {
    setChecking(true); setChecked(null);
    const next = await refreshUsage(true);
    setChecking(false);
    if (!next) { setChecked(null); return; }
    const still = limit.kind === "credits" ? (next.balanceCredits ?? 0) <= 0 : (allowanceFor(next.daily, chatModels(view))?.percent ?? 0) >= 100;
    setChecked(still ? "still" : "clear");
  }
  return <section className="insights-limit" role="status" aria-label={t(limit.kind === "credits" ? "insights.limit.creditsTitle" : "insights.limit.planTitle")}>
    <div className="insights-limit-copy">
      <strong>{t(limit.kind === "credits" ? "insights.limit.creditsTitle" : "insights.limit.planTitle")}</strong>
      <p>{[figure, limit.resetAt ? t("insights.limit.resets", { time: formatMoment(limit.resetAt) }) : null].filter(Boolean).join(" · ") || t(limit.kind === "credits" ? "insights.limit.creditsHint" : "insights.limit.planHint")}</p>
      {checked && <p className="insights-limit-check">{t(checked === "clear" ? "insights.limit.clear" : "insights.limit.still")}</p>}
      {problem && <p role="alert" className="insights-danger">{t("insights.limit.openFailed")}</p>}
    </div>
    <div className="insights-limit-actions">
      <button type="button" className="button" disabled={checking} onClick={() => void retry()}>{t(checking ? "insights.limit.checking" : "insights.limit.retry")}</button>
      <button type="button" className="button primary" onClick={() => { setProblem(false); void window.desktop.openCredits().catch(() => setProblem(true)); }}>{t("insights.limit.openCredits")}</button>
    </div>
  </section>;
}
