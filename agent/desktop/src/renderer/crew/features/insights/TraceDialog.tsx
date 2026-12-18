import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { X } from "lucide-react";
import type { RunRecord } from "../../../../main/crew-features/shell/ledger.js";
import { crewAgentName, type CrewBot, type RunEvent } from "../../../../shared.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import { useT } from "../../locales/use-locale.js";
import { formatCredits } from "../shell/api.js";
import { formatDuration, formatMoment, formatTokens } from "./format.js";
import { buildTrace, traceOrder, type Trace, type TraceStep } from "./trace.js";

const ROW = 26;

function useRunEvents(run: RunRecord): { events: RunEvent[] | null; problem: string } {
  const [events, setEvents] = useState<RunEvent[] | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    let current = true;
    void window.desktop.history(run.conversationId).then((turns) => {
      if (!current) return;
      const turn = turns.find((entry) => entry.id === run.runId);
      if (turn) setEvents(turn.events); else setProblem("missing");
    }, () => { if (current) setProblem("failed"); });
    return () => { current = false; };
  }, [run.conversationId, run.runId]);
  return { events, problem };
}

/** A step's name as a person reads it. */
function useStepTitle(bots: readonly CrewBot[]) {
  const t = useT();
  const modelName = useModelName();
  return (step: TraceStep) => {
    switch (step.kind) {
      case "model": return modelName(step.label);
      case "tool": return step.label;
      case "handoff": return t("insights.trace.handoff", { names: (step.detail ?? "").split(", ").map((agent) => bots.find((bot) => crewAgentName(bot) === agent.toLowerCase())?.name ?? agent).join(", ") });
      case "teammate": return step.detail || modelName(step.label);
    }
  };
}

function Detail({ step, title }: { step: TraceStep | null; title: string }) {
  const t = useT();
  const modelName = useModelName();
  if (!step) return <div className="insights-trace-detail" aria-live="polite"><p className="insights-muted">{t("insights.trace.pick")}</p></div>;
  const kind = t(`insights.trace.kind.${step.kind}`);
  return <div className="insights-trace-detail" aria-live="polite">
    <div className="insights-trace-detail-head"><strong title={title}>{title}</strong><span>{kind}{step.kind === "teammate" && step.label ? ` · ${modelName(step.label)}` : ""}</span></div>
    <dl>
      <div><dt>{t("insights.trace.duration")}</dt><dd>{step.open ? t("insights.trace.running", { time: formatDuration(step.end - step.start) }) : formatDuration(step.end - step.start)}</dd></div>
      {step.inputTokens !== undefined && <div><dt>{t("insights.trace.tokensIn")}</dt><dd>{formatTokens(step.inputTokens)}</dd></div>}
      {step.outputTokens !== undefined && <div><dt>{t("insights.trace.tokensOut")}</dt><dd>{formatTokens(step.outputTokens)}</dd></div>}
      {(step.kind === "model" || step.kind === "teammate") && <div><dt>{t("insights.credits")}</dt><dd>{formatCredits(step.credits ?? 0)}</dd></div>}
      {step.error && <div><dt>{t("insights.trace.result")}</dt><dd className="insights-danger">{t("insights.trace.failed")}</dd></div>}
    </dl>
    {step.tools && step.tools.length > 0 && <p className="insights-muted">{t("insights.trace.toolsUsed", { tools: step.tools.join(", ") })}</p>}
  </div>;
}

function Timeline({ trace, bots, botId }: { trace: Trace; bots: readonly CrewBot[]; botId: string }) {
  const t = useT();
  const title = useStepTitle(bots);
  const order = useMemo(() => traceOrder(trace), [trace]);
  const [active, setActive] = useState<string | null>(order[0]?.id ?? null);
  const refs = useRef(new Map<string, HTMLButtonElement>());
  const span = trace.end - trace.start;
  const lead = bots.find((bot) => bot.id === botId);
  const laneBot = (agent: string | null) => agent === null ? lead : bots.find((bot) => crewAgentName(bot) === agent);
  const move = (event: KeyboardEvent<HTMLDivElement>) => {
    const index = order.findIndex((step) => step.id === active);
    const next = event.key === "ArrowRight" || event.key === "ArrowDown" ? index + 1 : event.key === "ArrowLeft" || event.key === "ArrowUp" ? index - 1
      : event.key === "Home" ? 0 : event.key === "End" ? order.length - 1 : null;
    if (next === null) return;
    event.preventDefault();
    const step = order[Math.max(0, Math.min(order.length - 1, next))];
    if (step) { setActive(step.id); refs.current.get(step.id)?.focus(); }
  };
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const activeStep = order.find((step) => step.id === active) ?? null;
  return <>
    <div className="insights-trace" role="group" aria-label={t("insights.trace.timeline")} onKeyDown={move}>
      <div className="insights-trace-axis" aria-hidden>
        <span />
        <div>{ticks.map((tick) => <i key={tick} style={{ left: `${tick * 100}%` }}>{formatDuration(span * tick)}</i>)}</div>
      </div>
      {trace.lanes.map((lane) => {
        const bot = laneBot(lane.agent);
        const name = bot?.name ?? lane.agent ?? t("insights.trace.lead");
        return <div className="insights-trace-lane" key={lane.id} role="group" aria-label={t("insights.trace.lane", { name })}>
          <div className="insights-trace-name">{bot && <BotAvatar bot={bot} size={20} />}<span title={name}>{name}</span></div>
          <div className="insights-trace-track" style={{ height: lane.rows * ROW }}>
            {ticks.slice(1, -1).map((tick) => <i key={tick} className="insights-trace-grid" style={{ left: `${tick * 100}%` }} aria-hidden />)}
            {lane.steps.map((step) => {
              const left = ((step.start - trace.start) / span) * 100;
              const width = Math.max(((step.end - step.start) / span) * 100, 0);
              const label = title(step);
              const facts = [t(`insights.trace.kind.${step.kind}`), label, formatDuration(step.end - step.start),
                ...(step.inputTokens !== undefined ? [t("insights.trace.tokensLine", { input: formatTokens(step.inputTokens), output: formatTokens(step.outputTokens ?? 0) })] : []),
                ...(step.credits !== undefined ? [t("credits.amount", { amount: formatCredits(step.credits) })] : [])];
              return <button type="button" key={step.id} ref={(node) => { if (node) refs.current.set(step.id, node); else refs.current.delete(step.id); }}
                className="insights-trace-bar" data-kind={step.kind} data-error={step.error || undefined} data-active={active === step.id || undefined}
                tabIndex={active === step.id ? 0 : -1} aria-label={facts.join(", ")}
                style={{ left: `${Math.min(left, 99.4)}%`, width: `max(6px, ${Math.min(width, 100 - left)}%)`, top: step.row * ROW + 3 }}
                onMouseEnter={() => setActive(step.id)} onFocus={() => setActive(step.id)}>
                <span>{label}</span>
              </button>;
            })}
          </div>
        </div>;
      })}
    </div>
    <div className="insights-trace-legend" aria-hidden>
      <span data-kind="model">{t("insights.trace.kind.model")}</span>
      <span data-kind="tool">{t("insights.trace.kind.tool")}</span>
      <span data-kind="handoff">{t("insights.trace.kind.handoff")}</span>
    </div>
    <Detail step={activeStep} title={activeStep ? title(activeStep) : ""} />
  </>;
}

/** A run as a timeline: the answering bot's model responses and tools, and one lane per teammate it handed work to. */
export function TraceDialog({ run, bots, close }: { run: RunRecord; bots: readonly CrewBot[]; close: () => void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const { events, problem } = useRunEvents(run);
  const trace = useMemo(() => events ? buildTrace(events, run.endedAt ?? Date.now()) : null, [events, run.endedAt]);
  useEffect(() => { dialog.current?.showModal(); }, []);
  const name = bots.find((bot) => bot.id === run.botId)?.name ?? t("shell.removedBot");
  return <dialog ref={dialog} className="crew-dialog insights-trace-dialog" aria-label={t("insights.trace.title", { name })} onClose={close}
    onClick={(event) => { if (event.target === event.currentTarget) dialog.current?.close(); }}>
    <header className="insights-dialog-head">
      <div className="min-w-0">
        <h2>{t("insights.trace.title", { name })}</h2>
        <p>{[formatMoment(run.startedAt), trace ? formatDuration(trace.end - trace.start) : null,
          t("credits.amount", { amount: formatCredits(trace ? Math.max(trace.credits, run.credits) : run.credits) }),
          trace ? t("insights.tokensAmount", { amount: formatTokens(trace.inputTokens + trace.outputTokens) }) : null].filter(Boolean).join(" · ")}</p>
      </div>
      <button type="button" className="icon-button ml-auto" aria-label={t("insights.close")} onClick={() => dialog.current?.close()}><X size={16} /></button>
    </header>
    <div className="insights-dialog-body">
      {problem ? <p className="insights-muted">{t(problem === "missing" ? "insights.trace.missing" : "insights.trace.failedLoad")}</p>
        : !trace ? <p className="insights-muted">{t("insights.loading")}</p>
        : <Timeline trace={trace} bots={bots} botId={run.botId} />}
    </div>
  </dialog>;
}
