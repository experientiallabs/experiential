/** The automation side panel: what it is, its webhook or app source, its recent runs, and its actions. */
import { useState } from "react";
import { Pause, Pencil, Play, Trash2, X } from "lucide-react";
import type { AutomationRun, AutomationsSnapshot, WebhookCall } from "../../../main/crew/automations/types.js";
import { heldSummary } from "../../../main/crew/automations/holds.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import { useModelName } from "../../components/ModelPicker.js";
import type { CrewView } from "../slots/types.js";
import { callText, causeWord, chatName, creditsText, durationText, recordOf, problemText, runFailed, runOk, runText, runnerOf, sentence, statusLine, statusOf, triggerPhrase, weekHealth, type Entry } from "./logic.js";
import { act, api, closePage, removeWithUndo, setPage, useOnChanged } from "./store.js";
import { LinkButton, StatusDot, useCopied } from "./ui.js";
import { Attachments, ScriptSection } from "./Extras.js";

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return <div className="flex gap-3 py-1 text-xs"><dt className="w-24 shrink-0 text-muted">{label}</dt><dd className="min-w-0 flex-1 break-words">{children}</dd></div>;
}

/** One run: "today 9:00 AM · Done: Drafted a follow-up". Opens its chat when it has one. */
export function RunLine({ run, view, timeZone, now }: { run: AutomationRun; view: CrewView; timeZone: string; now: number }) {
  const when = formatInstant(run.startedAt ?? run.dueAt, timeZone, now);
  const tone = runFailed(run) ? "text-danger" : runOk(run) ? "text-ink" : "text-muted";
  const extra = [run.cause !== "schedule" ? `by ${causeWord[run.cause]}` : "", run.cause === "late" ? `late, was due ${formatInstant(run.dueAt, timeZone, now)}` : "",
    run.events && run.events > 1 ? `${run.events} app events` : "", run.startedAt && run.endedAt ? durationText(run.endedAt - run.startedAt) : "",
    run.credits ? creditsText(run.credits) : ""].filter(Boolean).join(" · ");
  const body = <>
    <span className="w-28 shrink-0 text-muted">{when}</span>
    <span className={`min-w-0 flex-1 ${tone}`}><span className="line-clamp-2">{runText(run)}</span>{extra && <span className="block text-[11px] text-muted">{extra}</span>}
      {run.scriptOutput && <span className="block truncate font-mono text-[11px] text-muted" title={run.scriptOutput}>{run.scriptOutput}</span>}</span>
  </>;
  const live = run.status === "running" || run.status === "queued";
  return <div className="flex items-start gap-1">
    {run.conversationId
      ? <button type="button" className="flex min-w-0 flex-1 gap-2 rounded-md px-1.5 py-1.5 text-left text-xs hover:bg-hover" onClick={() => { view.select(run.chat); closePage(); }}>{body}</button>
      : <div className="flex min-w-0 flex-1 gap-2 px-1.5 py-1.5 text-xs" title="This run has no conversation to open">{body}</div>}
    {live && <LinkButton onClick={() => void act(() => api.stopRun(run.id)).catch((error) => view.report(problemText(error)))}>Stop</LinkButton>}
  </div>;
}

function WebhookCard({ entry, snapshot, report }: { entry: Entry; snapshot: AutomationsSnapshot; report: (problem: string) => void }) {
  const hook = entry.webhook!;
  const [copied, copy] = useCopied();
  const [calls, setCalls] = useState<WebhookCall[] | null>(null);
  const [shown, setShown] = useState(10);
  const [confirm, setConfirm] = useState(false);
  const [note, setNote] = useState("");
  useOnChanged(() => { void api.calls(entry.id).then(setCalls, () => setCalls([])); }, [entry.id, hook.token]);
  const address = snapshot.webhookBase ? `${snapshot.webhookBase}/hooks/${hook.token}` : null;
  const run = (work: () => Promise<void>) => void work().catch((error) => report(problemText(error)));
  return <section aria-label="Web address" className="flex flex-col gap-2">
    <h3 className="text-xs font-semibold text-muted">Web address</h3>
    {address ? <code className="block break-all rounded-md bg-surface-subtle px-2 py-1.5 font-mono text-[11px]">{address}</code>
      : <p className="text-xs text-danger">{snapshot.webhookProblem ?? "The listener is starting."}</p>}
    <div className="flex flex-wrap gap-2">
      <button type="button" className="button" disabled={!address} onClick={() => run(() => copy("address", address!))}>{copied === "address" ? "Copied" : "Copy address"}</button>
      <button type="button" className="button" onClick={() => run(() => copy("secret", api.secret(entry.id)))}>{copied === "secret" ? "Copied" : "Copy secret"}</button>
      <button type="button" className="button" onClick={() => run(async () => { const call = await act(() => api.testWebhook(entry.id)); setNote(`Test: ${callText(call)}`); })}>Send test</button>
      <button type="button" className="button" onClick={() => setConfirm(true)}>Replace address</button>
    </div>
    {confirm && <p className="flex flex-wrap items-center gap-2 text-xs">The old address and secret stop working.
      <LinkButton tone="danger" onClick={() => run(async () => { const secret = await act(() => api.rotateSecret(entry.id)); setConfirm(false); await copy("secret", secret); setNote("Replaced. The new secret is copied."); })}>Replace</LinkButton>
      <LinkButton onClick={() => setConfirm(false)}>Cancel</LinkButton></p>}
    {note && <p role="status" className="text-xs text-muted">{note}</p>}
    <p className="text-xs text-muted">Keep the app open so it can receive.{hook.eventTypes.length > 0 && ` Only accepts: ${hook.eventTypes.join(", ")}.`}
      {hook.payloadFilter && ` Only when ${hook.payloadFilter.path} is "${hook.payloadFilter.equals}".`}</p>
    {hook.lastBody && <div className="text-xs"><p className="mb-1 text-muted">Last received {hook.lastReceivedAt ? formatInstant(hook.lastReceivedAt, snapshot.timeZone, snapshot.now) : ""}</p>
      <pre className="max-h-32 overflow-auto whitespace-pre-wrap break-all rounded-md bg-surface-subtle p-2 font-mono text-[11px]">{hook.lastBody}</pre></div>}
    <section aria-label="Recent calls" className="mt-2 flex flex-col">
    <h3 className="mb-1 text-xs font-semibold text-muted">Recent calls</h3>
    {calls === null ? <p className="text-xs text-muted">Loading...</p> : !calls.length ? <p className="text-xs text-muted">Nothing has arrived yet.</p> : <>
      {calls.slice(0, shown).map((call) => <details key={call.id} className="text-xs">
        <summary className="flex cursor-pointer gap-2 rounded-md px-1.5 py-1 hover:bg-hover">
          <span className="w-28 shrink-0 text-muted">{formatInstant(call.at, snapshot.timeZone, snapshot.now)}</span>
          <span className={call.outcome === "accepted" ? "" : "text-danger"}>{callText(call)}</span><span className="ml-auto text-muted">{call.status}</span>
        </summary>
        {call.preview ? <pre className="mx-1.5 mb-1 max-h-32 overflow-auto whitespace-pre-wrap break-all font-mono text-[11px] text-muted">{call.preview}</pre> : null}
      </details>)}
      {calls.length > shown && <LinkButton onClick={() => setShown(shown + 10)}>More</LinkButton>}
    </>}
    </section>
  </section>;
}

/** A-1049: the changes the last polls found; batched ones rode along with another run. */
function AppEvents({ entry, snapshot }: { entry: Entry; snapshot: AutomationsSnapshot }) {
  const [shown, setShown] = useState(6);
  const events = snapshot.appEvents.filter((event) => event.automationId === entry.id).sort((a, b) => b.at - a.at);
  return <section aria-label="Recent events" className="flex flex-col text-xs">
    <h3 className="mb-1 font-semibold text-muted">Recent events</h3>
    {events.length ? events.slice(0, shown).map((event) => <div key={event.id} className="flex gap-2 px-1.5 py-1">
      <span className="w-28 shrink-0 text-muted">{formatInstant(event.at, snapshot.timeZone, snapshot.now)}</span>
      <span className="min-w-0 flex-1 truncate" title={event.preview}>{event.preview}</span>
      <span className="shrink-0 text-muted">{event.batched ? "Added to a run" : event.runId ? "Started a run" : "Skipped"}</span>
    </div>) : <p className="text-muted">{entry.app?.lastDigest ? "Nothing new since the first check." : "Waiting for the first check."}</p>}
    {events.length > shown && <LinkButton onClick={() => setShown(shown + 10)}>More</LinkButton>}
  </section>;
}

export function AutomationPanel({ entry, snapshot, view, readOnly }: { entry: Entry; snapshot: AutomationsSnapshot; view: CrewView; readOnly: boolean }) {
  const modelName = useModelName();
  const [shown, setShown] = useState(10);
  const { timeZone, now } = snapshot;
  const runs = snapshot.runs.filter((run) => run.automationId === entry.id).sort((a, b) => (b.startedAt ?? b.dueAt) - (a.startedAt ?? a.dueAt));
  const runner = runnerOf(view.roster, entry.chat);
  const health = weekHealth(runs, now);
  // A-1124: runs the app kept from starting (a paused or capped bot), since the last real run.
  const held = heldSummary(snapshot.runs.filter((run) => run.automationId === entry.id), timeZone, now);
  const report = (error: unknown) => view.report(problemText(error));
  const waitingReview = statusOf(entry) === "running" && view.reviews.find((review) => review.conversationId === recordOf(view.roster, entry.chat)?.conversationId);
  return <aside aria-label={entry.name} className="flex h-full w-[380px] max-w-full shrink-0 flex-col border-l border-line bg-background max-[1000px]:absolute max-[1000px]:inset-y-0 max-[1000px]:right-0 max-[1000px]:z-10 max-[1000px]:shadow-[0_0_40px_rgb(0_0_0/.12)]">
    <header className="flex items-start gap-2 border-b border-line px-5 py-4">
      <h2 className="min-w-0 flex-1 text-[15px] font-semibold leading-snug tracking-[-0.02em]">{sentence(entry, view.roster, timeZone)}</h2>
      <button type="button" className="icon-button -mr-2 -mt-1" aria-label="Close details" onClick={() => setPage({ panel: null })}><X size={16} /></button>
    </header>
    <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-5 py-4">
      <div className="flex items-start gap-2 text-xs"><StatusDot status={statusOf(entry)} /><span className={entry.needs ? "text-danger" : ""}>{statusLine(entry, timeZone, now)}</span></div>
      {waitingReview && <p className="text-xs">Waiting for your approval to use {waitingReview.tool}. <LinkButton tone="accent" onClick={() => { view.select(entry.chat); closePage(); }}>Answer</LinkButton></p>}
      <dl>
        <Row label="Name">{entry.name}</Row>
        <Row label="When">{triggerPhrase(entry, timeZone)}</Row>
        <Row label="Who">{chatName(view.roster, entry.chat)}{runner && <span className="text-muted" title={runner.model}> · {modelName(runner.model)}</span>}</Row>
        <Row label="Does"><span className="whitespace-pre-wrap">{entry.instructions}</span></Row>
        {entry.kind === "schedule" && <Row label="Time zone">{entry.timeZone}</Row>}
        {entry.kind === "app" && entry.app && <Row label="Checks">{entry.app.connectorName} with {entry.app.tool}, every {entry.app.everyMinutes} minutes
          <span className="block text-muted">{entry.app.lastPolledAt ? `Last checked ${formatInstant(entry.app.lastPolledAt, timeZone, now)}` : "Waiting for the first check"}</span></Row>}
        <Row label="If still working">{entry.overlap === "skip" ? "Skip the new one" : "Run after it finishes"}</Row>
        <Row label="Stops after">{entry.timeoutMinutes} minutes{entry.durationMinutes ? <span className="text-muted"> · takes about {entry.durationMinutes}</span> : null}</Row>
        {entry.goal && <Row label="Works until done">at most {entry.goal.maxTurns} turns, {entry.goal.maxCredits} credits, {entry.goal.maxMinutes} minutes</Row>}
        {entry.retryAt && entry.retryAt > now && <Row label="Retry">{formatInstant(entry.retryAt, timeZone, now)}{entry.failures > 0 ? <span className="text-muted"> · failed {entry.failures} {entry.failures === 1 ? "time" : "times"}</span> : null}</Row>}
        {(entry.continuity || entry.runOnStartup) && <Row label="Also">{[entry.continuity && "Remembers the last run", entry.runOnStartup && "Runs when the app starts"].filter(Boolean).join(" · ")}</Row>}
      </dl>
      {entry.script && <ScriptSection entry={entry} readOnly={readOnly} />}
      {entry.kind === "app" && <AppEvents entry={entry} snapshot={snapshot} />}
      <Attachments entry={entry} disabled={readOnly} />
      {entry.kind === "webhook" && entry.webhook && <WebhookCard entry={entry} snapshot={snapshot} report={(problem) => view.report(problem)} />}
      <section aria-label="Recent runs" className="flex flex-col">
        <div className="mb-1 flex items-baseline gap-2"><h3 className="text-xs font-semibold text-muted">Recent runs</h3>
          {runs.length > 0 && <LinkButton onClick={() => setPage({ view: "runs", runsOf: entry.id, panel: null })}>All runs</LinkButton>}</div>
        {health && <p className="mb-1 text-[11px] text-muted">{health}</p>}
        {held && <p role="status" className="mb-1 text-[11px] text-danger">{held}</p>}
        {runs.length ? runs.slice(0, shown).map((run) => <RunLine key={run.id} run={run} view={view} timeZone={timeZone} now={now} />) : <p className="text-xs text-muted">No runs yet.</p>}
        {runs.length > shown && <LinkButton onClick={() => setShown(shown + 10)}>More</LinkButton>}
      </section>
    </div>
    <footer className="grid grid-cols-2 gap-2 border-t border-line px-5 py-3">
      <button type="button" className="button primary" disabled={readOnly} onClick={() => void act(() => api.runNow(entry.id)).catch(report)}><Play size={14} />Run now</button>
      <button type="button" className="button" disabled={readOnly} onClick={() => void act(() => api.setEnabled(entry.id, !entry.enabled)).catch(report)}>
        {entry.enabled ? <><Pause size={14} />Pause</> : <><Play size={14} />Resume</>}</button>
      <button type="button" className="button" disabled={readOnly} onClick={() => setPage({ editing: { kind: "editor", id: entry.id } })}><Pencil size={14} />Edit</button>
      <button type="button" className="button text-danger" disabled={readOnly} onClick={() => void removeWithUndo(entry.id, entry.name).catch(report)}><Trash2 size={14} />Delete</button>
    </footer>
  </aside>;
}
