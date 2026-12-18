/** Small shared pieces: step marks, the state icon of a step row, text buttons. */
import type { ReactNode } from "react";
import { Check, FileCode, FileText, Globe, LoaderCircle, Monitor, Sparkles, Split, SquareTerminal, Users, X } from "lucide-react";
import type { StepKind } from "../../../main/crew/workflows/types.js";
import { ConnectorMark } from "../../components/Connectors.js";
import { t, useT } from "../locales/use-locale.js";

const KIND_ICONS = { shell: SquareTerminal, program: FileCode, browser: Globe, file: FileText, ai: Sparkles, decide: Split, delegate: Users, computer: Monitor } as const;
export interface Mark { kind: StepKind; app?: string }

/** One round mark: an app's logo, or the step kind's icon. */
function OneMark({ mark, size }: { mark: Mark; size: number }) {
  if (mark.kind === "app" && mark.app) {
    return <span className="grid shrink-0 place-items-center overflow-hidden rounded-full bg-surface" style={{ width: size, height: size }}>
      <ConnectorMark id={mark.app.toLowerCase()} name={mark.app} className="size-full!" />
    </span>;
  }
  const Icon = mark.kind === "app" ? Sparkles : KIND_ICONS[mark.kind];
  return <span className="grid shrink-0 place-items-center rounded-full bg-surface-subtle text-muted" style={{ width: size, height: size }}><Icon size={Math.round(size * 0.55)} /></span>;
}

/** Up to four overlapping marks: each app or step kind once, newest last. */
export function Marks({ marks, size = 20 }: { marks: readonly Mark[]; size?: number }) {
  const unique: Mark[] = [];
  for (const mark of marks) {
    const key = mark.kind === "app" ? `app:${mark.app}` : mark.kind;
    const at = unique.findIndex((item) => (item.kind === "app" ? `app:${item.app}` : item.kind) === key);
    if (at >= 0) unique.splice(at, 1);
    unique.push(mark);
  }
  const shown = unique.slice(-4);
  if (!shown.length) return null;
  return <span className="flex shrink-0 items-center" aria-hidden="true">
    {shown.map((mark, index) => <span key={`${mark.kind}-${mark.app ?? ""}`} className="rounded-full ring-2 ring-surface transition-transform"
      style={{ marginInlineStart: index ? -Math.round(size * 0.3) : 0, zIndex: index }}><OneMark mark={mark} size={size} /></span>)}
  </span>;
}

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
    className={`shrink-0 rounded-[6px] px-1.5 py-0.5 text-xs font-medium hover:bg-hover ${tone === "danger" ? "text-danger" : "text-ink"}`}>{children}</button>;
}

/** "Judgement": the bot redoes this step with its own judgement. */
export function JudgementTag() {
  const t = useT();
  return <span className="shrink-0 font-mono text-[10px] tracking-[.08em] text-muted" title={t("automations.workflows.judgementTitle")}>{t("automations.workflows.ai")}</span>;
}

/** "1 step", "4 steps" in the window's language. */
export const stepsText = (count: number) => t("automations.workflows.steps", { count });
