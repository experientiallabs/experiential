/** Transcript cards: the trigger card, the deleted card, check-back and wait lines, and the routine run strip. */
import { useEffect, useState } from "react";
import { Zap } from "lucide-react";
import type { RunEvent, Turn } from "../../../shared.js";
import type { ToolView } from "../../events.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { chatName, creditsText, durationText, ranByCause, goalOfTurn, localTriggerPhrase, parseResult, problemText, runFailed, runStatusWord, statusOf, triggerAction, type CardAction } from "./logic.js";
import { act, api, openPage, useAutomations, useRunCards } from "./store.js";
import { useCopied } from "./ui.js";
import { CardLink } from "../chat/cards/CardLink.js";
import { Card } from "../../ui/index.js";

/** Card actions apply once: a card remembers what it already undid, across re-renders and chat switches. */
const settled = new Map<string, string>();
function useSettled(key: string): [string | undefined, (value: string) => void] {
  const [value, setValue] = useState(settled.get(key));
  return [value, (next) => { settled.set(key, next); setValue(next); }];
}

const heading: Record<CardAction, string> = { created: "automations.card.created", updated: "automations.card.updated", paused: "automations.card.paused", resumed: "automations.card.resumed", ran: "automations.card.ran" };

export function TriggerCard({ tool, toolId, turn, view }: { tool: ToolView; toolId: string; turn: Turn; view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const [done, setDone] = useSettled(`${turn.id}:${toolId}`);
  const [problem, setProblem] = useState("");
  const [copied, copy] = useCopied();
  if (!tool.done) return <Card padding="compact" className="crew-auto-card" aria-label={t("automations.card.automation")}><Zap size={13} className="text-muted" />{t("automations.card.settingUp")}</Card>;
  if (tool.error) return <Card padding="compact" className="crew-auto-card" aria-label={t("automations.card.automation")}><Zap size={13} className="text-muted" /><span className="text-danger">{tool.output.split("\n")[0]}</span></Card>;
  const result = parseResult(tool.output);
  const action = triggerAction(tool.output, tool.args);
  const entry = snapshot?.automations.find((item) => item.id === result.automationId);
  const run = (work: () => Promise<unknown>, after: string) => { setProblem(""); void work().then(() => setDone(after), (error) => setProblem(problemText(error))); };
  // Titled by the automation's short name; the line under it says when and where as the Automations list does.
  const title = entry?.name ?? (typeof tool.args.name === "string" && tool.args.name ? tool.args.name : t("automations.card.anAutomation"));
  const where = entry && snapshot ? [localTriggerPhrase(entry, snapshot.timeZone, snapshot.now), chatName(view.roster, entry.chat)] : [];
  // A one-off's next run is its trigger; say it once.
  const once = entry?.kind === "schedule" && entry.schedule?.kind === "once";
  const status = entry && snapshot ? (statusOf(entry) === "needs" ? t("automations.line.needs", { reason: entry.needs!.detail }) : !entry.enabled ? t("automations.status.paused")
    : entry.nextAt ? (once ? null : t("automations.preview.next", { time: formatInstant(entry.nextAt, snapshot.timeZone, snapshot.now) }))
    : entry.lastRun ? t("automations.card.lastRan", { time: formatInstant(entry.lastRun.startedAt ?? entry.lastRun.dueAt, snapshot.timeZone, snapshot.now) }) : t("automations.card.notYet")) : null;
  const address = entry?.webhook && snapshot?.webhookBase ? `${snapshot.webhookBase}/hooks/${entry.webhook.token}` : null;
  const canUndo = action === "created" ? !!entry : !!result.undoToken;
  const headline = t("automations.card.title", { action: t(heading[action]), title });
  return <Card padding="compact" className="crew-auto-card" aria-label={headline}>
    <Zap size={13} className="shrink-0 text-accent" aria-hidden="true" />
    <strong className="min-w-0 flex-1 basis-[60%] font-medium">{title}</strong>
    <span className="flex w-full items-center gap-1 ps-5">
      <span className="me-auto text-muted">{done ?? (!snapshot ? "" : entry ? [...where, status].filter(Boolean).join(" · ") : t("automations.card.deleted"))}</span>
      {entry && !done && <>
        <CardLink onClick={() => run(() => act(() => api.setEnabled(entry.id, !entry.enabled)), entry.enabled ? t("automations.card.paused") : t("automations.card.resumed"))}>{t(entry.enabled ? "automations.pause" : "automations.resume")}</CardLink>
        <CardLink onClick={() => openPage({ panel: entry.id, editing: { kind: "editor", id: entry.id } })}>{t("common.edit")}</CardLink>
        {address && <CardLink onClick={() => void copy("address", address).catch(() => setProblem(t("automations.card.copyFailed")))}>{copied ? t("automations.copied") : t("automations.copyAddress")}</CardLink>}
      </>}
      {canUndo && !done && <CardLink onClick={() => run(() => action === "created" ? act(() => api.remove(entry!.id)) : act(() => api.undo(result.undoToken!)), t("automations.card.undone"))}>{t("automations.undo")}</CardLink>}
    </span>
    {problem && <p role="alert" className="w-full ps-5 text-danger">{problem}</p>}
  </Card>;
}

export function DeletedCard({ tool, toolId, turn }: { tool: ToolView; toolId: string; turn: Turn }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const [done, setDone] = useSettled(`${turn.id}:${toolId}`);
  const [problem, setProblem] = useState("");
  if (!tool.done || tool.error) return null;
  const result = parseResult(tool.output);
  // The tool's result names it, so one that never ran still reads by its name.
  const name = result.name ?? snapshot?.runs.find((run) => run.automationId === result.automationId)?.name ?? (typeof tool.args.name === "string" ? tool.args.name : t("automations.card.anAutomation"));
  const back = !!snapshot?.automations.some((entry) => entry.id === result.automationId);
  return <Card padding="compact" className="crew-auto-card" aria-label={t("automations.card.deletedName", { name })}>
    <Zap size={13} className="shrink-0 text-muted" aria-hidden="true" />
    <span className="me-auto">{back || done ? t("automations.card.restoredName", { name }) : t("automations.card.deletedName", { name })}</span>
    {result.undoToken && !back && !done && <CardLink onClick={() => void act(() => api.undo(result.undoToken!)).then(() => setDone("restored"), (error) => setProblem(problemText(error)))}>{t("automations.undo")}</CardLink>}
    {problem && <p role="alert" className="w-full text-danger">{problem}</p>}
  </Card>;
}

/** C-218: one quiet line for a check-back or a wait, with Cancel while it is pending. */
export function WaitLine({ tool, toolId, turn, kind }: { tool: ToolView; toolId: string; turn: Turn; kind: "check-back" | "wait" }) {
  const t = useT();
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
    text = kind === "check-back" ? t("automations.card.willCheckBack", { time: formatInstant(at, zone, now) }) : t("automations.card.waitingUntil", { label: wait.label, time: formatInstant(wait.endsAt, zone, now) });
  } else text = done === "cancelled" ? t("automations.card.cancelled") : !snapshot ? "" : t(kind === "check-back" ? "automations.card.checkedBack" : "automations.card.doneWaiting");
  return <p className="my-1 flex items-center gap-2 text-xs text-muted" aria-label={t(kind === "check-back" ? "automations.calendar.checkBack" : "automations.card.wait")}>
    <span>{text}</span>
    {wait && !done && <CardLink onClick={() => void act(() => api.cancelWait(wait.id)).then(() => setDone("cancelled"), (error) => setProblem(problemText(error)))}>{t("common.cancel")}</CardLink>}
    {problem && <span role="alert" className="text-danger">{problem}</span>}
  </p>;
}

/**
 * C-220 / A-1095 / A-1098: the header of a run an automation started: which one and why, how it
 * went (status, time taken, credits), when it runs next, and a retry when one is due. Goal turns
 * get the goal strip instead.
 */
export function RunHeader({ turn, view, running }: { event: RunEvent; turn: Turn; view?: CrewView; running?: boolean }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const visible = useRunCards();
  const [report, setReport] = useState(false);
  const run = snapshot?.runs.find((entry) => entry.runId === turn.id);
  // GP-20: a finished run read in its chat is seen; the Automations page marks the ones not seen yet.
  useEffect(() => { if (run && !run.seen && run.endedAt) void api.markSeen([run.id]).catch(() => undefined); }, [run?.id, run?.seen, run?.endedAt]);
  if (!run || !snapshot || !visible || run.cause === "goal" || goalOfTurn(snapshot.goals, turn.id)) return null;
  const { timeZone, now } = snapshot;
  const entry = snapshot.automations.find((item) => item.id === run.automationId);
  const status = run.startedAt && run.endedAt ? t("automations.run.statusTook", { status: runStatusWord(run.status), duration: durationText(run.endedAt - run.startedAt) }) : runStatusWord(run.status);
  const bad = runFailed(run) || run.status === "stopped";
  const waiting = !!view?.reviews.some((review) => review.conversationId === run.conversationId);
  const facts = [ranByCause(run.cause, formatInstant(run.startedAt ?? run.dueAt, timeZone, now)),
    run.cause === "late" ? t("automations.run.late", { time: formatInstant(run.dueAt, timeZone, now) }) : "",
    run.events && run.events > 1 ? t("automations.run.appEvents", { count: run.events }) : "",
    run.credits ? creditsText(run.credits) : ""].filter(Boolean);
  return <section className="mb-3 border-b border-line pb-2 text-xs" aria-label={t("automations.card.run")}>
    <div className="flex flex-wrap items-center gap-x-1.5 text-muted">
      <Zap size={12} className="text-accent" aria-hidden="true" /><span className="font-semibold text-ink">{run.name}</span>
      <span>· {facts.join(" · ")}</span>
      <span className={bad ? "text-danger" : run.status === "done" ? "text-ink-soft" : ""}>· {status}</span>
      {entry && <CardLink onClick={() => openPage({ panel: entry.id })}>{t("automations.open")}</CardLink>}
      {/* GP-20: the run's facts in full; the approval it waits on; every run of this automation. */}
      <CardLink onClick={() => setReport(!report)}>{t(report ? "automations.card.hideReport" : "automations.card.showReport")}</CardLink>
      {running && waiting && <CardLink onClick={() => document.querySelector("[aria-label='Tool approval']")?.scrollIntoView({ block: "center" })}>{t("automations.card.review")}</CardLink>}
      <CardLink onClick={() => openPage({ view: "runs", runsOf: run.automationId, panel: null })}>{t("automations.card.runLogs")}</CardLink>
    </div>
    {report && <dl className="mt-1 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-muted" aria-label={t("automations.card.report")}>
      <dt>{t("automations.card.reportStatus")}</dt><dd className="text-ink">{status}</dd>
      <dt>{t("automations.card.reportStarted")}</dt><dd className="text-ink">{formatInstant(run.startedAt ?? run.dueAt, timeZone, now)}</dd>
      {run.summary && <><dt>{t("automations.card.reportSummary")}</dt><dd className="text-ink">{run.summary}</dd></>}
      {run.detail && <><dt>{t("automations.card.reportDetail")}</dt><dd className="text-ink">{run.detail}</dd></>}
      <dt>{t("automations.card.reportCredits")}</dt><dd className="text-ink">{creditsText(run.credits ?? 0)}</dd>
    </dl>}
    {bad && run.detail && <p className="mt-0.5 text-danger">{run.detail}</p>}
    {run.scriptOutput && <p className="mt-0.5 line-clamp-2 font-mono text-meta text-muted" title={run.scriptOutput}>{run.scriptOutput}</p>}
    {entry?.retryAt && entry.retryAt > now ? <p className="mt-0.5 text-muted">{t("automations.card.retryingAt", { time: formatInstant(entry.retryAt, timeZone, now) })}</p>
      : entry?.nextAt && entry.enabled ? <p className="mt-0.5 text-muted">{t("automations.card.nextRun", { time: formatInstant(entry.nextAt, timeZone, now) })}</p> : null}
  </section>;
}
