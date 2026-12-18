/** Transcript cards: the trigger card, the deleted card, check-back and wait lines, and the routine run strip. */
import { useState, type ReactNode } from "react";
import { ChevronDown, Zap } from "lucide-react";
import type { RunEvent, Turn } from "../../../shared.js";
import type { ToolView } from "../../events.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import type { CrewView } from "../slots/types.js";
import { causeWord, creditsText, durationText, goalOfTurn, parseResult, problemText, runFailed, runStatusWord, sentence, statusOf, triggerAction, type CardAction } from "./logic.js";
import { act, api, openPage, useAutomations, useRunCards } from "./store.js";
import { LinkButton, useCopied } from "./ui.js";

/** Card actions apply once: a card remembers what it already undid, across re-renders and chat switches. */
const settled = new Map<string, string>();
function useSettled(key: string): [string | undefined, (value: string) => void] {
  const [value, setValue] = useState(settled.get(key));
  return [value, (next) => { settled.set(key, next); setValue(next); }];
}

const heading: Record<CardAction, string> = { created: "Set up", updated: "Updated", paused: "Paused", resumed: "Resumed", ran: "Ran now" };
const strip = "my-2 flex flex-wrap items-center gap-x-2 gap-y-1 rounded-[10px] bg-surface-subtle px-4 py-2.5 text-xs";

export function TriggerCard({ tool, toolId, turn, view }: { tool: ToolView; toolId: string; turn: Turn; view: CrewView }) {
  const { snapshot } = useAutomations();
  const [done, setDone] = useSettled(`${turn.id}:${toolId}`);
  const [problem, setProblem] = useState("");
  const [copied, copy] = useCopied();
  if (!tool.done) return <section className={strip} aria-label="Automation"><Zap size={13} className="text-muted" />Setting up...</section>;
  if (tool.error) return <section className={strip} aria-label="Automation"><Zap size={13} className="text-muted" /><span className="text-danger">{tool.output.split("\n")[0]}</span></section>;
  const result = parseResult(tool.output);
  const action = triggerAction(tool.output, tool.args);
  const entry = snapshot?.automations.find((item) => item.id === result.automationId);
  const run = (work: () => Promise<unknown>, after: string) => { setProblem(""); void work().then(() => setDone(after), (error) => setProblem(problemText(error))); };
  const title = entry && snapshot ? sentence(entry, view.roster, snapshot.timeZone) : typeof tool.args.name === "string" ? tool.args.name : "an automation";
  const status = entry && snapshot ? (statusOf(entry) === "needs" ? `Needs you: ${entry.needs!.detail}` : !entry.enabled ? "Paused"
    : entry.nextAt ? `Next: ${formatInstant(entry.nextAt, snapshot.timeZone, snapshot.now)}`
    : entry.lastRun ? `Last ran ${formatInstant(entry.lastRun.startedAt ?? entry.lastRun.dueAt, snapshot.timeZone, snapshot.now)}` : "Hasn't run yet") : null;
  const address = entry?.webhook && snapshot?.webhookBase ? `${snapshot.webhookBase}/hooks/${entry.webhook.token}` : null;
  const canUndo = action === "created" ? !!entry : !!result.undoToken;
  return <section className={strip} aria-label={`${heading[action]}: ${title}`}>
    <Zap size={13} className="shrink-0 text-accent" aria-hidden="true" />
    <strong className="min-w-0 flex-1 basis-[60%] font-medium">{heading[action]}: {title}</strong>
    <span className="flex w-full items-center gap-1 pl-5">
      <span className="mr-auto text-muted">{done ?? (!snapshot ? "" : entry ? status : "Deleted")}</span>
      {entry && !done && <>
        <LinkButton onClick={() => run(() => act(() => api.setEnabled(entry.id, !entry.enabled)), entry.enabled ? "Paused" : "Resumed")}>{entry.enabled ? "Pause" : "Resume"}</LinkButton>
        <LinkButton onClick={() => openPage({ panel: entry.id, editing: { kind: "editor", id: entry.id } })}>Edit</LinkButton>
        {address && <LinkButton onClick={() => void copy("address", address).catch(() => setProblem("Could not copy."))}>{copied ? "Copied" : "Copy address"}</LinkButton>}
      </>}
      {canUndo && !done && <LinkButton tone="accent" onClick={() => run(() => action === "created" ? act(() => api.remove(entry!.id)) : act(() => api.undo(result.undoToken!)), "Undone")}>Undo</LinkButton>}
    </span>
    {problem && <p role="alert" className="w-full pl-5 text-danger">{problem}</p>}
  </section>;
}

export function DeletedCard({ tool, toolId, turn }: { tool: ToolView; toolId: string; turn: Turn }) {
  const { snapshot } = useAutomations();
  const [done, setDone] = useSettled(`${turn.id}:${toolId}`);
  const [problem, setProblem] = useState("");
  if (!tool.done || tool.error) return null;
  const result = parseResult(tool.output);
  const name = snapshot?.runs.find((run) => run.automationId === result.automationId)?.name ?? (typeof tool.args.name === "string" ? tool.args.name : "an automation");
  const back = !!snapshot?.automations.some((entry) => entry.id === result.automationId);
  return <section className={strip} aria-label={`Deleted ${name}`}>
    <Zap size={13} className="shrink-0 text-muted" aria-hidden="true" />
    <span className="mr-auto">{back || done ? `Restored ${name}` : `Deleted ${name}`}</span>
    {result.undoToken && !back && !done && <LinkButton tone="accent" onClick={() => void act(() => api.undo(result.undoToken!)).then(() => setDone("restored"), (error) => setProblem(problemText(error)))}>Undo</LinkButton>}
    {problem && <p role="alert" className="w-full text-danger">{problem}</p>}
  </section>;
}

/** C-218: one quiet line for a check-back or a wait, with Cancel while it is pending. */
export function WaitLine({ tool, toolId, turn, kind }: { tool: ToolView; toolId: string; turn: Turn; kind: "check-back" | "wait" }) {
  const { snapshot } = useAutomations();
  const [done, setDone] = useSettled(`${turn.id}:${toolId}`);
  const [problem, setProblem] = useState("");
  if (!tool.done || tool.error) return null;
  const { waitId } = parseResult(tool.output);
  const wait = snapshot?.waits.find((entry) => entry.id === waitId);
  const zone = snapshot?.timeZone ?? Intl.DateTimeFormat().resolvedOptions().timeZone;
  const now = snapshot?.now ?? Date.now();
  let text: string;
  if (wait) {
    const at = wait.condition.kind === "time" ? wait.condition.at : wait.endsAt;
    text = kind === "check-back" ? `Will check back ${formatInstant(at, zone, now)}` : `Waiting until ${wait.label} · ends ${formatInstant(wait.endsAt, zone, now)}`;
  } else text = done === "cancelled" ? "Cancelled" : !snapshot ? "" : kind === "check-back" ? "Checked back" : "Done waiting";
  return <p className="my-1 flex items-center gap-2 text-xs text-muted" aria-label={kind === "check-back" ? "Check back" : "Wait"}>
    <span>{text}</span>
    {wait && !done && <LinkButton onClick={() => void act(() => api.cancelWait(wait.id)).then(() => setDone("cancelled"), (error) => setProblem(problemText(error)))}>Cancel</LinkButton>}
    {problem && <span role="alert" className="text-danger">{problem}</span>}
  </p>;
}

/** A-1100: the request an automation sent reads as a quiet note, not as a message from the user. */
export function RunPrompt({ turn, prompt, bubble }: { turn: Turn; prompt: string; bubble: ReactNode }) {
  const { snapshot } = useAutomations();
  const run = snapshot?.runs.find((entry) => entry.runId === turn.id);
  if (!run) return bubble;
  // A goal's later turns are the same request again: say which turn instead of repeating the goal.
  const goal = snapshot ? goalOfTurn(snapshot.goals, turn.id) : undefined;
  const turnIndex = goal ? goal.runIds.indexOf(turn.id) : 0;
  const label = goal && turnIndex > 0 ? `Goal, turn ${turnIndex + 1}` : `Request from ${run.name}`;
  return <details className="group ml-auto max-w-[560px] text-xs text-muted" aria-label="Automation request">
    <summary className="flex cursor-pointer list-none items-center justify-end gap-1.5 hover:text-ink-soft"><Zap size={12} aria-hidden="true" />{label}<ChevronDown size={12} className="transition-transform group-open:rotate-180" aria-hidden="true" /></summary>
    <p className="mt-2 whitespace-pre-wrap rounded-[6px] bg-surface-subtle px-3 py-2 text-left leading-5 text-ink-soft">{prompt}</p>
  </details>;
}

/**
 * C-220 / A-1095 / A-1098: the header of a run an automation started: which one and why, how it
 * went (status, time taken, credits), when it runs next, and a retry when one is due. Goal turns
 * get the goal strip instead.
 */
export function RunHeader({ turn }: { event: RunEvent; turn: Turn }) {
  const { snapshot } = useAutomations();
  const visible = useRunCards();
  const run = snapshot?.runs.find((entry) => entry.runId === turn.id);
  if (!run || !snapshot || !visible || run.cause === "goal" || goalOfTurn(snapshot.goals, turn.id)) return null;
  const { timeZone, now } = snapshot;
  const entry = snapshot.automations.find((item) => item.id === run.automationId);
  const by = run.cause === "manual" ? "you" : causeWord[run.cause];
  const took = run.startedAt && run.endedAt ? ` in ${durationText(run.endedAt - run.startedAt)}` : "";
  const bad = runFailed(run) || run.status === "stopped";
  const facts = [`ran by ${by} · ${formatInstant(run.startedAt ?? run.dueAt, timeZone, now)}`,
    run.cause === "late" ? `late, was due ${formatInstant(run.dueAt, timeZone, now)}` : "",
    run.events && run.events > 1 ? `${run.events} app events` : "",
    run.credits ? creditsText(run.credits) : ""].filter(Boolean);
  return <section className="mb-3 border-b border-line pb-2 text-xs" aria-label="Automation run">
    <div className="flex flex-wrap items-center gap-x-1.5 text-muted">
      <Zap size={12} className="text-accent" aria-hidden="true" /><span className="font-semibold text-ink">{run.name}</span>
      <span>· {facts.join(" · ")}</span>
      <span className={bad ? "text-danger" : run.status === "done" ? "text-ink-soft" : ""}>· {runStatusWord[run.status]}{took}</span>
      {entry && <LinkButton tone="accent" onClick={() => openPage({ panel: entry.id })}>Open</LinkButton>}
    </div>
    {bad && run.detail && <p className="mt-0.5 text-danger">{run.detail}</p>}
    {run.scriptOutput && <p className="mt-0.5 line-clamp-2 font-mono text-[11px] text-muted" title={run.scriptOutput}>{run.scriptOutput}</p>}
    {entry?.retryAt && entry.retryAt > now ? <p className="mt-0.5 text-muted">Retrying at {formatInstant(entry.retryAt, timeZone, now)}</p>
      : entry?.nextAt && entry.enabled ? <p className="mt-0.5 text-muted">Next run {formatInstant(entry.nextAt, timeZone, now)}</p> : null}
  </section>;
}
