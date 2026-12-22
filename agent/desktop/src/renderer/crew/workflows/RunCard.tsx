/**
 * A saved workflow's run in the transcript: one card per run (on its last call in the turn), the
 * status, a row per step with decisions and their cases, Go on after a failed step, Add path for a
 * case nobody saved steps for, keeping a fix, and the last runs. Also the card of a bot's edit.
 */
import { useEffect, useState } from "react";
import type { Turn } from "../../../shared.js";
import { classify, toolCalls } from "../../../main/crew/workflows/classify.js";
import { COMPUTER_ACTION_TOOLS, RUN_HEADER, RUN_TOOL, type RunRecord, type RunStep, type Step, type Workflow } from "../../../main/crew/workflows/types.js";
import type { ToolView } from "../../events.js";
import type { CrewView } from "../slots/types.js";
import { fixApplies } from "../../../main/crew/workflows/edit.js";
import { resumeText } from "./command.js";
import { api, problemText, useRun, useWorkflows } from "./store.js";
import { t, useT } from "../locales/use-locale.js";
import { listText } from "../automations/logic.js";
import { JudgementTag, StateIcon, stepsText, type RowState } from "./ui.js";
import { CardLink } from "../chat/cards/CardLink.js";

/** The run token a `run_workflow` call belongs to: its resume argument, else its result's header. */
export function runToken(tool: Pick<ToolView, "args" | "output">): string | null {
  if (typeof tool.args.resume === "string" && /^wr-/.test(tool.args.resume)) return tool.args.resume;
  return RUN_HEADER.exec(tool.output)?.[1] ?? null;
}

const ago = (at: number, now = Date.now()) => {
  const minutes = Math.round((now - at) / 60_000);
  if (minutes < 1) return t("automations.workflows.justNow");
  if (minutes < 60) return t("automations.workflows.minAgo", { count: minutes });
  const hours = Math.round(minutes / 60);
  return hours < 24 ? t("automations.workflows.hoursAgo", { count: hours }) : t("automations.workflows.daysAgo", { count: Math.round(hours / 24) });
};

function rowState(step: RunStep | undefined, run: RunRecord, running: boolean): RowState {
  switch (step?.state) {
    case "done": return "done";
    case "failed": return "failed";
    case "skipped": return "skipped";
    case "not-taken": return "not-taken";
    case "handed": return running && run.status === "running" ? "running" : "waiting";
    default: return "waiting";
  }
}

/** A computer step's progress: "{done} of {total}" while it works or after, and where the exact actions stopped. */
function ActionProgress({ step, state, record, live }: { step: Step; state: RowState; record: RunStep | undefined; live: number }) {
  const t = useT();
  if (step.kind !== "computer" || step.actions.length < 2) return null;
  const total = step.actions.length;
  const done = state === "running" ? Math.min(live, total) : record?.progress?.done;
  return done === undefined ? null : <span className="shrink-0 text-meta tabular-nums text-muted">{t("workflows.computer.progress", { done, total })}</span>;
}
function StoppedLine({ stoppedAt }: { stoppedAt: { action: number; why: string } }) {
  const t = useT();
  return <p className="ms-5 text-xs text-muted">{t("workflows.computer.stopped", { action: stoppedAt.action, why: stoppedAt.why })}</p>;
}

function Row({ step, state, record, indent, live = 0 }: { step: Step; state: RowState; record: RunStep | undefined; indent: boolean; live?: number }) {
  const t = useT();
  const muted = state === "waiting" || state === "skipped" || state === "not-taken";
  return <li className={`py-1 ${indent ? "ms-5" : ""}`}>
    <div className="flex items-center gap-2 text-[13px]">
      <StateIcon state={state} />
      <span className={`min-w-0 flex-1 truncate ${muted ? "text-muted" : ""} ${state === "running" ? "animate-pulse motion-reduce:animate-none" : ""}`}>{step.label}</span>
      {state === "skipped" && <span className="text-meta text-muted">{t("automations.workflows.skipped")}</span>}
      {state === "not-taken" && <span className="text-meta text-muted">{t("automations.workflows.notThisTime")}</span>}
      {step.judgement && <JudgementTag />}
      {(record?.rounds ?? 0) > 1 && <span className="text-meta text-muted">{t("automations.workflows.roundsCount", { count: record!.rounds! })}</span>}
      {step.kind === "computer" && <ActionProgress step={step} state={state} record={record} live={live} />}
    </div>
    {step.kind === "computer" && record?.progress?.stoppedAt && state !== "running" && <StoppedLine stoppedAt={record.progress.stoppedAt} />}
    {/* A failed check is its own line; its error says the same, so it is not printed twice. */}
    {record?.error && !(record.check && !record.check.passed && record.error.includes(record.check.text)) && <p className="ms-5 text-xs text-danger">{record.error}</p>}
    {record?.check && <p className={`ms-5 text-xs ${record.check.passed ? "text-muted" : "text-danger"}`}>{t(record.check.passed ? "automations.workflows.checkPassed" : "automations.workflows.checkFailed", { text: record.check.text })}</p>}
    {record?.output && step.kind === "delegate" && <details className="ms-5 text-xs"><summary className="cursor-pointer text-muted">{t("automations.workflows.whatCameBack")}</summary>
      <p className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap break-words">{record.output}</p></details>}
  </li>;
}

function Steps({ workflow, run, running, live }: { workflow: Workflow; run: RunRecord; running: boolean; live: number }) {
  const t = useT();
  const byId = new Map(run.steps.map((step) => [step.id, step]));
  return <ol className="mt-2">
    {workflow.steps.map((step) => {
      const record = byId.get(step.id);
      const state = rowState(record, run, running);
      if (step.kind !== "decide") return step.when ? null : <Row key={step.id} step={step} state={state} record={record} indent={false} live={live} />;
      const chosen = run.chosen[step.id];
      return <li key={step.id} className="py-1">
        <div className="flex items-center gap-2 text-[13px]"><StateIcon state={state} /><span className="min-w-0 flex-1 truncate">{t("automations.workflows.decide", { question: step.question })}</span></div>
        <div className="ms-5 mt-1 flex flex-wrap gap-1">{[...step.cases.map((item) => item.name), ...(chosen && !step.cases.some((item) => item.name === chosen) ? [chosen] : [])].map((name) =>
          <span key={name} className={`rounded-control px-1.5 py-0.5 text-meta ${name === chosen ? "bg-accent-soft text-ink" : "text-muted"}`}>{name}</span>)}</div>
        {step.cases.map((item) => {
          const branch = workflow.steps.filter((entry) => entry.when?.decide === step.id && entry.when.case === item.name);
          if (!branch.length) return null;
          return <div key={item.name} className="ms-5 mt-1"><p className="text-meta text-muted">{t("automations.workflows.ifCase", { name: item.name })}</p>
            <ol>{branch.map((entry) => <Row key={entry.id} step={entry} state={rowState(byId.get(entry.id), run, running)} record={byId.get(entry.id)} indent live={live} />)}</ol></div>;
        })}
      </li>;
    })}
  </ol>;
}

function History({ name, token }: { name: string; token: string }) {
  const t = useT();
  const [runs, setRuns] = useState<RunRecord[] | null>(null);
  return <details className="mt-2 text-xs" onToggle={(event) => { if ((event.target as HTMLDetailsElement).open && !runs) void api.runs(name).then(setRuns, () => setRuns([])); }}>
    <summary className="cursor-pointer text-muted">{t("automations.workflows.lastRuns")}</summary>
    <ul className="mt-1">{(runs ?? []).filter((run) => run.token !== token).slice(0, 5).map((run) => <li key={run.token} className="flex gap-2 py-0.5">
      <span className={run.status === "stopped" ? "text-danger" : ""}>{run.status === "finished" ? t("automations.workflows.finished") : run.status === "stopped" ? (run.stoppedAt ? t("automations.workflows.stoppedAt", { step: run.stoppedAt }) : t("automations.workflows.stoppedAtAStep")) : t(run.status === "expired" ? "automations.workflows.expired" : "automations.workflows.waiting")}</span>
      {run.savedInputs.length > 0 && <span className="text-muted">{t("automations.workflows.usedSaved", { inputs: listText(run.savedInputs) })}</span>}
      <span className="ms-auto text-muted">{ago(run.startedAt)}</span>
    </li>)}{runs && runs.length <= 1 && <li className="text-muted">{t("automations.workflows.noOtherRuns")}</li>}</ul>
  </details>;
}

export function RunCard({ tool, toolId, turn, running, view }: { tool: ToolView; toolId: string; turn: Turn; running: boolean; view: CrewView }) {
  const t = useT();
  const token = runToken(tool);
  const calls = toolCalls(turn.events);
  const mine = calls.filter((call) => call.name === RUN_TOOL && runToken(call) === token);
  const run = useRun(token);
  const [workflow, setWorkflow] = useState<Workflow | null>(null);
  const [notice, setNotice] = useState<{ text: string; undo?: string } | null>(null);
  const [problem, setProblem] = useState("");
  const { list } = useWorkflows();
  const sha = list?.find((item) => item.name === run?.name)?.sha;
  useEffect(() => {
    if (!run?.name) return;
    void api.read(run.name).then((value) => setWorkflow(value?.workflow ?? null), () => undefined);
  }, [run?.name, sha]);

  // One card per run: only its last call in this turn draws it.
  if (mine.at(-1)?.id !== toolId) return null;
  if (!token) return tool.error ? <p role="alert" className="my-2 text-xs text-danger">{tool.output.trim() || t("automations.workflows.couldNotStart")}</p>
    : <p className="my-2 text-xs text-muted">{t("automations.workflows.starting")}</p>;
  // A run that went on in a later message shows its card there; here, one line.
  const later = view.turns.some((other) => other.index > turn.index && toolCalls(other.events).some((call) => call.name === RUN_TOOL && runToken(call) === token));
  if (later) return <p className="my-2 text-xs text-muted">{run?.name ? t("automations.workflows.goesOnBelow", { name: run.name }) : t("automations.workflows.goesOnBelowAny")}</p>;
  if (!run || !workflow) return <p className="my-2 text-xs text-muted">{t("automations.workflows.loadingRun")}</p>;

  const done = run.steps.filter((step) => step.state === "done").length;
  const stopped = run.status === "stopped";
  // GP-21: a run the app did entirely itself says so.
  const exact = run.status === "finished" && run.steps.some((step) => step.replayed) && run.steps.every((step) => step.state !== "done" || step.replayed);
  const status = t(stopped ? "automations.workflows.stoppedFailed" : exact ? "automations.workflows.exactReplay" : run.status === "finished" ? "automations.workflows.finished" : run.status === "expired" ? "automations.workflows.expired" : running ? "automations.workflows.running" : "automations.workflows.waitingGoOn");
  const pill = stopped ? t("automations.workflows.stopped") : run.status === "running" && running ? t("automations.workflows.runningCount", { count: done }) : stepsText(workflow.steps.length);
  const failedStep = workflow.steps.find((step) => step.id === run.stoppedAt);
  // Offered only for a fix it can keep (a command fix belongs to a shell step).
  const recoveredStep = run.recovered?.fix ? workflow.steps.find((step) => step.id === run.recovered!.step) : undefined;
  const fixable = !!recoveredStep && fixApplies(recoveredStep, run.recovered!.fix!);
  const act = (action: () => Promise<{ undo: string }>, text: string) => {
    setProblem("");
    void action().then((result) => setNotice({ text, undo: result.undo }), (error) => setProblem(problemText(error)));
  };
  // A path for a case nobody saved: the bot's own steps after its last call to the run.
  const lastCall = calls.findIndex((call) => call.id === toolId);
  // Desktop actions the bot finished since its last call to the run: a working computer step's progress.
  const live = calls.slice(lastCall + 1).filter((call) => (COMPUTER_ACTION_TOOLS as readonly string[]).includes(call.name) && call.done && !call.error).length;
  const pathSteps = calls.slice(lastCall + 1).flatMap((call) => { const classified = classify(call); return classified && !call.error ? [classified.step] : []; });

  return <section className="my-2 max-w-[560px] rounded-surface bg-surface-subtle px-4 py-3" aria-label={t("automations.workflows.runOf", { name: run.name })}>
    <div className="flex items-baseline gap-2">
      <strong className="min-w-0 flex-1 truncate text-[13px]">{run.summary}</strong>
      <span className={`shrink-0 text-xs ${stopped ? "text-danger" : "text-muted"}`}>{pill}</span>
    </div>
    <p className="text-xs text-muted">{status}</p>
    <Steps workflow={workflow} run={run} running={running} live={live} />
    <div className="mt-2 flex flex-wrap items-center gap-1">
      {stopped && failedStep && !running && <CardLink onClick={() => view.insert(resumeText(failedStep.label, run.token))}>{t("automations.workflows.goOn")}</CardLink>}
      {run.unsavedCase && !running && !notice && pathSteps.length > 0 && <CardLink onClick={() => act(() => api.addPath(run.name, run.unsavedCase!.decide, run.unsavedCase!.case, pathSteps), t("automations.workflows.pathAdded", { name: run.unsavedCase!.case }))}>{t("automations.workflows.addPath")}</CardLink>}
      {fixable && !running && !notice && <CardLink onClick={() => act(() => api.keepFix(run.token), t("automations.workflows.updatedFix"))}>{t("automations.workflows.updateFix")}</CardLink>}
    </div>
    {notice && <p role="status" className="mt-1 flex items-center gap-2 text-xs">{notice.text}
      {notice.undo && <CardLink onClick={() => void api.undo(notice.undo!).then(() => setNotice({ text: t("automations.workflows.changeUndone") }), (error) => setProblem(problemText(error)))}>{t("automations.undo")}</CardLink>}</p>}
    {problem && <p role="alert" className="mt-1 text-xs text-danger">{problem}</p>}
    <History name={run.name} token={run.token} />
  </section>;
}

/** A bot changed a saved workflow: the change, with Undo. */
export function EditCard({ tool, running }: { tool: ToolView; running: boolean }) {
  const t = useT();
  const [state, setState] = useState<"idle" | "undone" | string>("idle");
  const name = typeof tool.args.name === "string" ? tool.args.name.replace(/^\//, "") : "workflow";
  const undo = /Undo token: (wu-[a-f0-9]+)/.exec(tool.output)?.[1];
  if (!tool.done) return <p className="my-2 text-xs text-muted">{t(running ? "automations.workflows.changing" : "automations.workflows.didNotChange", { name })}</p>;
  if (tool.error) return <p role="alert" className="my-2 text-xs text-danger">{t("automations.workflows.couldntChange", { name, problem: tool.output.trim() })}</p>;
  if (tool.args.action === "undo") return <p className="my-2 text-xs text-muted">{t("automations.workflows.undidChange", { name })}</p>;
  return <p className="my-2 flex items-center gap-2 text-xs">
    <span>{t(state === "undone" ? "automations.workflows.changeToUndone" : "automations.workflows.updatedName", { name })}</span>
    {undo && state === "idle" && <CardLink onClick={() => void api.undo(undo).then(() => setState("undone"), (error) => setState(problemText(error)))}>{t("automations.undo")}</CardLink>}
    {state !== "idle" && state !== "undone" && <span role="alert" className="text-danger">{state}</span>}
  </p>;
}
