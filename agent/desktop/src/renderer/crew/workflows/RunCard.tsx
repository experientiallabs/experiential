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
import { useT } from "../locales/use-locale.js";
import { api, problemText, useRun, useWorkflows } from "./store.js";
import { LinkButton, plural, StateIcon, type RowState } from "./ui.js";

/** The run token a `run_workflow` call belongs to: its resume argument, else its result's header. */
export function runToken(tool: Pick<ToolView, "args" | "output">): string | null {
  if (typeof tool.args.resume === "string" && /^wr-/.test(tool.args.resume)) return tool.args.resume;
  return RUN_HEADER.exec(tool.output)?.[1] ?? null;
}

const ago = (at: number, now = Date.now()) => {
  const minutes = Math.round((now - at) / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  return hours < 24 ? `${hours} h ago` : `${Math.round(hours / 24)} d ago`;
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
  return done === undefined ? null : <span className="shrink-0 text-[11px] tabular-nums text-muted">{t("workflows.computer.progress", { done, total })}</span>;
}
function StoppedLine({ stoppedAt }: { stoppedAt: { action: number; why: string } }) {
  const t = useT();
  return <p className="ml-5 text-xs text-muted">{t("workflows.computer.stopped", { action: stoppedAt.action, why: stoppedAt.why })}</p>;
}

function Row({ step, state, record, indent, live = 0 }: { step: Step; state: RowState; record: RunStep | undefined; indent: boolean; live?: number }) {
  const muted = state === "waiting" || state === "skipped" || state === "not-taken";
  return <li className={`py-1 ${indent ? "ml-5" : ""}`}>
    <div className="flex items-center gap-2 text-[13px]">
      <StateIcon state={state} />
      <span className={`min-w-0 flex-1 truncate ${muted ? "text-muted" : ""} ${state === "running" ? "animate-pulse motion-reduce:animate-none" : ""}`}>{step.label}</span>
      {state === "skipped" && <span className="text-[11px] text-muted">skipped</span>}
      {state === "not-taken" && <span className="text-[11px] text-muted">not this time</span>}
      {step.judgement && <span className="shrink-0 font-mono text-[10px] tracking-[.08em] text-muted">AI</span>}
      {step.kind === "computer" && <ActionProgress step={step} state={state} record={record} live={live} />}
    </div>
    {step.kind === "computer" && record?.progress?.stoppedAt && state !== "running" && <StoppedLine stoppedAt={record.progress.stoppedAt} />}
    {record?.error && <p className="ml-5 text-xs text-danger">{record.error}</p>}
    {record?.check && <p className={`ml-5 text-xs ${record.check.passed ? "text-muted" : "text-danger"}`}>{record.check.passed ? "Check passed" : "Check failed"}: {record.check.text}</p>}
    {record?.output && step.kind === "delegate" && <details className="ml-5 text-xs"><summary className="cursor-pointer text-muted">What came back</summary>
      <p className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap break-words">{record.output}</p></details>}
  </li>;
}

function Steps({ workflow, run, running, live }: { workflow: Workflow; run: RunRecord; running: boolean; live: number }) {
  const byId = new Map(run.steps.map((step) => [step.id, step]));
  return <ol className="mt-2">
    {workflow.steps.map((step) => {
      const record = byId.get(step.id);
      const state = rowState(record, run, running);
      if (step.kind !== "decide") return step.when ? null : <Row key={step.id} step={step} state={state} record={record} indent={false} live={live} />;
      const chosen = run.chosen[step.id];
      return <li key={step.id} className="py-1">
        <div className="flex items-center gap-2 text-[13px]"><StateIcon state={state} /><span className="min-w-0 flex-1 truncate">Decide: {step.question}</span></div>
        <div className="ml-5 mt-1 flex flex-wrap gap-1">{[...step.cases.map((item) => item.name), ...(chosen && !step.cases.some((item) => item.name === chosen) ? [chosen] : [])].map((name) =>
          <span key={name} className={`rounded-[6px] px-1.5 py-0.5 text-[11px] ${name === chosen ? "bg-accent-soft text-ink" : "text-muted"}`}>{name}</span>)}</div>
        {step.cases.map((item) => {
          const branch = workflow.steps.filter((entry) => entry.when?.decide === step.id && entry.when.case === item.name);
          if (!branch.length) return null;
          return <div key={item.name} className="ml-5 mt-1"><p className="text-[11px] text-muted">If {item.name}</p>
            <ol>{branch.map((entry) => <Row key={entry.id} step={entry} state={rowState(byId.get(entry.id), run, running)} record={byId.get(entry.id)} indent live={live} />)}</ol></div>;
        })}
      </li>;
    })}
  </ol>;
}

function History({ name, token }: { name: string; token: string }) {
  const [runs, setRuns] = useState<RunRecord[] | null>(null);
  return <details className="mt-2 text-xs" onToggle={(event) => { if ((event.target as HTMLDetailsElement).open && !runs) void api.runs(name).then(setRuns, () => setRuns([])); }}>
    <summary className="cursor-pointer text-muted">Last runs</summary>
    <ul className="mt-1">{(runs ?? []).filter((run) => run.token !== token).slice(0, 5).map((run) => <li key={run.token} className="flex gap-2 py-0.5">
      <span className={run.status === "stopped" ? "text-danger" : ""}>{run.status === "finished" ? "Finished" : run.status === "stopped" ? `Stopped at ${run.stoppedAt ?? "a step"}` : run.status === "expired" ? "Expired" : "Waiting"}</span>
      {run.savedInputs.length > 0 && <span className="text-muted">used saved {run.savedInputs.join(", ")}</span>}
      <span className="ml-auto text-muted">{ago(run.startedAt)}</span>
    </li>)}{runs && runs.length <= 1 && <li className="text-muted">No other runs yet.</li>}</ul>
  </details>;
}

export function RunCard({ tool, toolId, turn, running, view }: { tool: ToolView; toolId: string; turn: Turn; running: boolean; view: CrewView }) {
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
  if (!token) return tool.error ? <p role="alert" className="my-2 text-xs text-danger">{tool.output.trim() || "The workflow could not start."}</p>
    : <p className="my-2 text-xs text-muted">Starting the workflow...</p>;
  // A run that went on in a later message shows its card there; here, one line.
  const later = view.turns.some((other) => other.index > turn.index && toolCalls(other.events).some((call) => call.name === RUN_TOOL && runToken(call) === token));
  if (later) return <p className="my-2 text-xs text-muted">Ran /{run?.name ?? "the workflow"}; it goes on below.</p>;
  if (!run || !workflow) return <p className="my-2 text-xs text-muted">Loading the run...</p>;

  const done = run.steps.filter((step) => step.state === "done").length;
  const stopped = run.status === "stopped";
  const status = stopped ? "Stopped at a failed step" : run.status === "finished" ? "Finished" : run.status === "expired" ? "Expired" : running ? "Running..." : "Waiting to go on";
  const pill = stopped ? "Stopped" : run.status === "running" && running ? `Running... ${done}` : plural(workflow.steps.length, "step");
  const failedStep = workflow.steps.find((step) => step.id === run.stoppedAt);
  const act = (action: () => Promise<{ undo: string }>, text: string) => {
    setProblem("");
    void action().then((result) => setNotice({ text, undo: result.undo }), (error) => setProblem(problemText(error)));
  };
  // A path for a case nobody saved: the bot's own steps after its last call to the run.
  const lastCall = calls.findIndex((call) => call.id === toolId);
  // Desktop actions the bot finished since its last call to the run: a working computer step's progress.
  const live = calls.slice(lastCall + 1).filter((call) => (COMPUTER_ACTION_TOOLS as readonly string[]).includes(call.name) && call.done && !call.error).length;
  const pathSteps = calls.slice(lastCall + 1).flatMap((call) => { const classified = classify(call); return classified && !call.error ? [classified.step] : []; });

  return <section className="my-2 max-w-[560px] rounded-[10px] bg-surface-subtle px-4 py-3" aria-label={`Run of ${run.name}`}>
    <div className="flex items-baseline gap-2">
      <strong className="min-w-0 flex-1 truncate text-[13px]">{run.summary}</strong>
      <span className={`shrink-0 text-xs ${stopped ? "text-danger" : "text-muted"}`}>{pill}</span>
    </div>
    <p className="text-[11px] text-muted">/{run.name} · {status}</p>
    <Steps workflow={workflow} run={run} running={running} live={live} />
    <div className="mt-2 flex flex-wrap items-center gap-1">
      {stopped && failedStep && !running && <LinkButton onClick={() => view.insert(`Go on with the run from "${failedStep.label}": resume run ${run.token}.`)}>Go on</LinkButton>}
      {run.unsavedCase && !running && !notice && pathSteps.length > 0 && <LinkButton onClick={() => act(() => api.addPath(run.name, run.unsavedCase!.decide, run.unsavedCase!.case, pathSteps), `"${run.unsavedCase!.case}" path added`)}>Add path</LinkButton>}
      {run.recovered?.fix && !running && !notice && <LinkButton onClick={() => act(() => api.keepFix(run.token), "Updated with the fix")}>Update with this fix</LinkButton>}
    </div>
    {notice && <p role="status" className="mt-1 flex items-center gap-2 text-xs">{notice.text}
      {notice.undo && <LinkButton onClick={() => void api.undo(notice.undo!).then(() => setNotice({ text: "Change undone" }), (error) => setProblem(problemText(error)))}>Undo</LinkButton>}</p>}
    {problem && <p role="alert" className="mt-1 text-xs text-danger">{problem}</p>}
    <History name={run.name} token={run.token} />
  </section>;
}

/** A bot changed a saved workflow: the change, with Undo. */
export function EditCard({ tool, running }: { tool: ToolView; running: boolean }) {
  const [state, setState] = useState<"idle" | "undone" | string>("idle");
  const name = typeof tool.args.name === "string" ? tool.args.name.replace(/^\//, "") : "workflow";
  const undo = /Undo token: (wu-[a-f0-9]+)/.exec(tool.output)?.[1];
  if (!tool.done) return <p className="my-2 text-xs text-muted">{running ? `Changing /${name}...` : `Did not change /${name}.`}</p>;
  if (tool.error) return <p role="alert" className="my-2 text-xs text-danger">Couldn't change /{name}: {tool.output.trim()}</p>;
  if (tool.args.action === "undo") return <p className="my-2 text-xs text-muted">Undid a change to /{name}.</p>;
  return <p className="my-2 flex items-center gap-2 text-xs">
    <span>{state === "undone" ? `Change to /${name} undone` : `Updated /${name}`}</span>
    {undo && state === "idle" && <LinkButton onClick={() => void api.undo(undo).then(() => setState("undone"), (error) => setState(problemText(error)))}>Undo</LinkButton>}
    {state !== "idle" && state !== "undone" && <span role="alert" className="text-danger">{state}</span>}
  </p>;
}
