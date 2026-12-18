import { TeammateQuestion } from "../cards/index.js";
import type { TeammateQuestion as TeammateQuestionInfo } from "./handoffs.js";
import { useState, type ReactNode } from "react";
import { Check, ChevronRight, Circle, LoaderCircle, Minus, X } from "lucide-react";
import type { CrewBot } from "../../../../shared.js";
import { Markdown } from "../../../components/Markdown.js";
import { BotAvatar } from "../../Avatar.js";
import type { Delegation } from "../../crew-events.js";
import type { HandoffUsage } from "./handoffs.js";
import { PLAN_STATE_WORDS, PLAN_STEP_WORDS, type PlanStepState, type PlanView } from "./plan.js";
import { count, formatElapsed, outputTail, STATUS_WORDS, type Step, type StepStatus } from "./steps.js";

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
  const [all, setAll] = useState(false);
  const shown = all ? plan.steps : plan.steps.slice(0, PLAN_PREVIEW);
  return <section className="crew-act-card" aria-label={`${name}'s plan`}>
    <header className="crew-act-head">
      <strong>{name}'s plan</strong>
      <span>{plan.done} of {count(plan.total, "step")}</span>
      <span className="crew-act-state" data-state={plan.state}>{PLAN_STATE_WORDS[plan.state]}</span>
    </header>
    <ol className="crew-plan">{shown.map((step, index) => <li key={index} data-state={step.state}>
      <StateIcon state={step.state} spin={plan.state === "running"} />
      <span className="crew-plan-text">{step.content}</span>
      <span className="crew-act-meta">{PLAN_STEP_WORDS[step.state]}</span>
    </li>)}</ol>
    {!all && plan.steps.length > PLAN_PREVIEW && <button type="button" className="crew-act-more" onClick={() => setAll(true)}>Show all {plan.total} steps</button>}
  </section>;
}

function Detail({ label, children }: { label: string; children: ReactNode }) {
  return <div className="crew-step-detail"><span>{label}</span>{children}</div>;
}

function inputText(step: Step): string {
  if (step.tool === "bash" && typeof step.args.command === "string") return step.args.command;
  return JSON.stringify(step.args, null, 2);
}

export function StepRow({ step, running }: { step: Step; running: boolean }) {
  return <details className="crew-step" data-status={step.status}>
    <summary>
      <ChevronRight size={12} className="crew-step-chevron" aria-hidden="true" />
      <StateIcon state={step.status} spin={running} />
      <span className="crew-step-label">{step.label}</span>
      {step.detail && <code className="crew-step-target" title={step.detail}>{step.detail}</code>}
      <span className="crew-act-meta" data-tone={step.status === "failed" ? "danger" : undefined}>
        {STATUS_WORDS[step.status]}{step.durationMs !== null && step.durationMs >= 1000 ? ` · ${formatElapsed(step.durationMs)}` : ""}
      </span>
    </summary>
    <div className="crew-step-body">
      <Detail label="Tool"><code>{step.tool}</code></Detail>
      <Detail label="Input"><pre>{inputText(step)}</pre></Detail>
      <Detail label="Result">{step.output.trim()
        ? <pre data-tone={step.status === "failed" ? "danger" : undefined}>{outputTail(step.output, 4000)}</pre>
        : <p className="text-muted">{step.status === "running" ? "Waiting for the tool to finish…" : "No output was recorded"}</p>}</Detail>
    </div>
  </details>;
}

export function StepList({ steps, running }: { steps: Step[]; running: boolean }) {
  const [all, setAll] = useState(false);
  const shown = all || running ? steps : steps.slice(0, STEP_PREVIEW);
  return <div className="crew-steps">
    {shown.map((step) => <StepRow key={step.id} step={step} running={running} />)}
    {shown.length < steps.length && <button type="button" className="crew-act-more" onClick={() => setAll(true)}>Show every step <span className="text-muted">+{steps.length - shown.length} more</span></button>}
  </div>;
}

const HANDOFF_WORDS = { working: "Working", done: "Done", failed: "Failed" } as const;

export function Handoff({ item, teammate, running, usage, question, lead }: {
  item: Delegation; teammate: CrewBot | undefined; running: boolean; usage: HandoffUsage | undefined; question?: TeammateQuestionInfo; lead: string;
}) {
  const name = teammate?.name ?? item.agent;
  const status = item.status === "working" && !running ? "stopped" : item.status;
  const word = status === "stopped" ? "Stopped" : HANDOFF_WORDS[item.status];
  return <section className="crew-act-card crew-handoff-card" data-status={status} aria-label={`Handed to ${name}`}>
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
      <summary>Details{usage ? <span className="crew-act-meta">{usage.input.toLocaleString("en-US")} input · {usage.output.toLocaleString("en-US")} output tokens</span> : null}</summary>
      <Detail label="Prompt"><p className="crew-handoff-prompt">{item.task}</p></Detail>
      {usage && usage.tools.length > 0 && <Detail label="Activity"><p className="text-muted">{usage.tools.join(", ")}</p></Detail>}
    </details>}
    {item.answer && <div className="crew-handoff-report"><span className="crew-act-label">Final report</span><Markdown content={item.answer} /></div>}
    {question && <TeammateQuestion question={question} teammate={name} handle={item.agent} lead={lead} running={running} />}
    {item.problem && <p role="alert" className="crew-handoff-problem">{item.problem}</p>}
  </section>;
}

export function Narration({ progress }: { progress: string[] }) {
  const [open, setOpen] = useState(false);
  if (progress.length === 0) return null;
  return <div className="crew-narration">
    <button type="button" className="crew-act-more" aria-expanded={open} onClick={() => setOpen(!open)}>
      {open ? "Hide progress messages" : "Show progress messages"}<span className="text-muted"> {progress.length}</span>
    </button>
    {open && <div className="crew-narration-list">{progress.map((text, index) => <div key={index} className="crew-narration-item"><Markdown content={text} /></div>)}</div>}
  </div>;
}
