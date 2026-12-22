/** Small shared pieces: the state icon of a step row, text buttons. */
import type { ReactNode } from "react";
import { Check, LoaderCircle, X } from "lucide-react";
import { t, useT } from "../locales/use-locale.js";

export type RowState = "running" | "done" | "failed" | "waiting" | "skipped" | "not-taken";
/** The icon at the start of a step row. */
export function StateIcon({ state }: { state: RowState }) {
  const t = useT();
  switch (state) {
    case "running": return <LoaderCircle size={13} className="shrink-0 animate-spin text-muted motion-reduce:animate-none" aria-label={t("automations.workflows.stateRunning")} />;
    case "done": return <Check size={13} className="shrink-0 text-accent" aria-label={t("automations.workflows.stateDone")} />;
    case "failed": return <X size={13} className="shrink-0 text-danger" aria-label={t("automations.workflows.stateFailed")} />;
    default: return <span className="size-[13px] shrink-0" aria-hidden="true"><span className="m-[4px] block size-[5px] rounded-full bg-line-strong" /></span>;
  }
}

/** A text-only action, for inline Undo, Show steps and the like. */
export function LinkButton({ children, onClick, disabled, tone, label }: { children: ReactNode; onClick: () => void; disabled?: boolean; tone?: "danger"; label?: string }) {
  return <button type="button" aria-label={label} disabled={disabled} onClick={onClick}
    className={`shrink-0 rounded-control px-1.5 py-0.5 text-xs font-medium hover:bg-hover focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent disabled:opacity-50 ${tone === "danger" ? "text-danger" : "text-ink"}`}>{children}</button>;
}

/** "Judgement": the bot redoes this step with its own judgement. */
export function JudgementTag() {
  const t = useT();
  return <span className="shrink-0 font-mono text-meta tracking-[.08em] text-muted" title={t("automations.workflows.judgementTitle")}>{t("automations.workflows.ai")}</span>;
}

/** "1 step", "4 steps" in the window's language. */
export const stepsText = (count: number) => t("automations.workflows.steps", { count });

/** GP-21: what a saved workflow is made of ("· Command, File, AI"), once per kind in step order. */
export function StepMarks({ kinds }: { kinds: readonly string[] }) {
  const t = useT();
  const unique = [...new Set(kinds)];
  if (!unique.length) return null;
  return <span data-step-marks aria-label={t("automations.workflows.stepKinds")}> · {unique.map((kind) => t(`automations.workflows.kind.${kind}`)).join(", ")}</span>;
}
