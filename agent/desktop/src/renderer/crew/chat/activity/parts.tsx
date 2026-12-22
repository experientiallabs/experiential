import { TeammateQuestion } from "../cards/index.js";
import type { TeammateQuestion as TeammateQuestionInfo } from "./handoffs.js";
import { useContext, useState, type ReactNode } from "react";
import { Check, ChevronRight, Circle, LoaderCircle, Minus, X } from "lucide-react";
import type { CrewBot } from "../../../../shared.js";
import { Markdown } from "../../../components/Markdown.js";
import { BotAvatar } from "../../Avatar.js";
import type { Delegation } from "../../crew-events.js";
import type { HandoffUsage } from "./handoffs.js";
import { PLAN_STATE_WORDS, PLAN_STEP_WORDS, type PlanStepState, type PlanView } from "./plan.js";
import { formatElapsed, outputTail, STATUS_WORDS, type Step, type StepStatus } from "./steps.js";
import { useT } from "../../locales/use-locale.js";
import { CrewViewContext } from "../../view.js";
import { chatApi, problemText } from "../useConversation.js";
import { Card } from "../../../ui/index.js";

const PLAN_PREVIEW = 5;
const STEP_PREVIEW = 6;

/** A small state mark; the word beside it carries the meaning. */
export function StateIcon({ state, spin }: { state: StepStatus | PlanStepState; spin: boolean }) {
  switch (state) {
    case "running": case "in_progress": return <LoaderCircle size={13} className={`flex-none text-muted ${spin ? "animate-spin" : ""}`} aria-hidden="true" />;
    case "completed": case "done": return <Check size={13} className="flex-none text-muted" aria-hidden="true" />;
    case "failed": return <X size={13} className="flex-none text-danger" aria-hidden="true" />;
    case "no_result": case "not_finished": return <Minus size={13} className="flex-none text-muted" aria-hidden="true" />;
    case "todo": return <Circle size={11} className="flex-none text-muted" aria-hidden="true" />;
  }
}

export function PlanCard({ plan, name }: { plan: PlanView; name: string }) {
  const t = useT();
  const [all, setAll] = useState(false);
  const shown = all ? plan.steps : plan.steps.slice(0, PLAN_PREVIEW);
  return <Card padding="compact" className="crew-act-card" aria-label={t("chatui.plan.title", { name })}>
    <header className="crew-act-head">
      <strong>{t("chatui.plan.title", { name })}</strong>
      <span>{t("chatui.plan.progress", { done: plan.done, count: plan.total })}</span>
      <span className="crew-act-state" data-state={plan.state}>{t(PLAN_STATE_WORDS[plan.state])}</span>
    </header>
    <ol className="crew-plan">{shown.map((step, index) => <li key={index} data-state={step.state}>
      <StateIcon state={step.state} spin={plan.state === "running"} />
      <span className="crew-plan-text">{step.content}</span>
      {/* "Not finished" is said once, on the header; the rows keep the dash. */}
      {step.state !== "not_finished" && <span className="crew-act-meta">{t(PLAN_STEP_WORDS[step.state])}</span>}
    </li>)}</ol>
    {!all && plan.steps.length > PLAN_PREVIEW && <button type="button" className="crew-act-more" onClick={() => setAll(true)}>{t("chatui.plan.showAll", { count: plan.total })}</button>}
  </Card>;
}

function Detail({ label, children }: { label: string; children: ReactNode }) {
  return <div className="crew-step-detail"><span>{label}</span>{children}</div>;
}

function inputText(step: Step): string {
  if (step.tool === "bash" && typeof step.args.command === "string") return step.args.command;
  return JSON.stringify(step.args, null, 2);
}

/**
 * A step's result: its last 4,000 characters, and on request the whole of a longer one, read from the
 * conversation's model transcript (a step's event keeps only the tail).
 */
function StepOutput({ id, output, failed }: { id: string; output: string; failed: boolean }) {
  const t = useT();
  const conversationId = useContext(CrewViewContext)?.conversationId ?? null;
  const [full, setFull] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const long = output.replace(/\s+$/, "").length > RESULT_PREVIEW;
  const load = () => {
    setProblem(null);
    if (!conversationId) { setFull(output); return; }
    void chatApi.toolResult(conversationId, id).then((text) => setFull(text ?? output), (error: Error) => setProblem(problemText(error)));
  };
  return <>
    <pre data-tone={failed ? "danger" : undefined}>{full !== null ? full.replace(/\s+$/, "") : outputTail(output, RESULT_PREVIEW)}</pre>
    {long && full === null && <button type="button" className="crew-act-more" onClick={load}>{t("chatui.step.loadFull")}</button>}
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </>;
}
const RESULT_PREVIEW = 4000;

export function StepRow({ step, running }: { step: Step; running: boolean }) {
  const t = useT();
  return <details className="crew-step" data-status={step.status}>
    <summary>
      <ChevronRight size={12} className="crew-step-chevron" aria-hidden="true" />
      <StateIcon state={step.status} spin={running} />
      <span className="crew-step-label">{step.label}</span>
      {step.detail && <code className="crew-step-target" title={step.detail}>{step.detail}</code>}
      <span className="crew-act-meta" data-tone={step.status === "failed" ? "danger" : undefined}>
        {/* A running row is in the present tense with a spinner; the word "Running" beside it would say it twice. */}
        {step.status === "running" ? "" : t(STATUS_WORDS[step.status])}{step.durationMs !== null && step.durationMs >= 1000 ? ` · ${formatElapsed(step.durationMs)}` : ""}
      </span>
    </summary>
    <div className="crew-step-body">
      <Detail label={t("chatui.step.detail.tool")}><code>{step.tool}</code></Detail>
      <Detail label={t("chatui.step.detail.input")}><pre>{inputText(step)}</pre></Detail>
      <Detail label={t("chatui.step.detail.result")}>{step.output.trim()
        ? <StepOutput id={step.id} output={step.output} failed={step.status === "failed"} />
        : <p className="text-muted">{step.status === "running" ? t("chatui.step.waiting") : t("chatui.step.noOutput")}</p>}</Detail>
    </div>
  </details>;
}

export function StepList({ steps, running }: { steps: Step[]; running: boolean }) {
  const t = useT();
  const [all, setAll] = useState(false);
  const shown = all || running ? steps : steps.slice(0, STEP_PREVIEW);
  return <div className="crew-steps">
    {shown.map((step) => <StepRow key={step.id} step={step} running={running} />)}
    {shown.length < steps.length && <button type="button" className="crew-act-more" onClick={() => setAll(true)}>{t("chatui.step.showEvery")} <span className="text-muted">{t("chatui.step.more", { count: steps.length - shown.length })}</span></button>}
  </div>;
}

/** Locale keys of a hand-off's state. */
const HANDOFF_WORDS = { working: "crew.thread.workingLabel", done: "chatui.plan.done", failed: "chatui.status.failed" } as const;

export function Handoff({ item, teammate, running, usage, question, lead }: {
  item: Delegation; teammate: CrewBot | undefined; running: boolean; usage: HandoffUsage | undefined; question?: TeammateQuestionInfo; lead: string;
}) {
  const t = useT();
  const name = teammate?.name ?? item.agent;
  const status = item.status === "working" && !running ? "stopped" : item.status;
  const word = t(status === "stopped" ? "chatui.plan.stopped" : HANDOFF_WORDS[item.status]);
  return <Card padding="compact" className="crew-act-card crew-handoff-card" data-status={status} aria-label={t("crew.thread.handedTo", { name })}>
    <header className="crew-act-head">
      {teammate && <BotAvatar bot={teammate} size={20} state={status === "working" ? "working" : undefined} />}
      <strong>{name}</strong>
      {teammate?.role && <span className="crew-handoff-role">{teammate.role}</span>}
      <span className="crew-act-state" data-state={status === "working" ? "running" : status === "done" ? "done" : status === "failed" ? "failed" : "stopped"}>
        {status === "working" && <LoaderCircle size={12} className="animate-spin" aria-hidden="true" />}{word}
      </span>
    </header>
    <p className="crew-handoff-task" title={item.task}>{item.task}</p>
    {(usage || item.task.length > 160) && <details className="crew-handoff-more">
      <summary>{t("chatui.handoff.details")}{usage ? <span className="crew-act-meta">{t("chatui.handoff.tokens", { input: usage.input.toLocaleString(), output: usage.output.toLocaleString() })}</span> : null}</summary>
      <Detail label={t("chatui.handoff.prompt")}><p className="crew-handoff-prompt">{item.task}</p></Detail>
      {usage && usage.tools.length > 0 && <Detail label={t("chatui.heading.activity")}><p className="text-muted">{usage.tools.join(", ")}</p></Detail>}
    </details>}
    {item.answer && <div className="crew-handoff-report"><span className="crew-act-label">{t("chatui.handoff.report")}</span><Markdown content={item.answer} /></div>}
    {question && <TeammateQuestion question={question} teammate={name} handle={item.agent} lead={lead} running={running} />}
    {item.problem && <p role="alert" className="crew-handoff-problem">{item.problem}</p>}
  </Card>;
}

export function Narration({ progress }: { progress: string[] }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  if (progress.length === 0) return null;
  return <div className="crew-narration">
    <button type="button" className="crew-act-more" aria-expanded={open} onClick={() => setOpen(!open)}>
      {open ? t("chatui.narration.hide") : t("chatui.narration.show")}<span className="text-muted"> {progress.length}</span>
    </button>
    {open && <div className="crew-narration-list">{progress.map((text, index) => <div key={index} className="crew-narration-item"><Markdown content={text} /></div>)}</div>}
  </div>;
}
