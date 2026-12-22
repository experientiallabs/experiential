/** The automation side panel: what it is, its webhook or app source, its recent runs, and its actions. */
import { useState } from "react";
import { Check, Copy, Eye, EyeOff, Pause, Pencil, Play, X } from "lucide-react";
import { Button, IconButton, ModelName, type MenuEntry } from "../../ui/index.js";
import type { AutomationRun, AutomationsSnapshot, WebhookCall } from "../../../main/crew/automations/types.js";
import { heldSummary } from "../../../main/crew/automations/holds.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { byCause, callText, chatName, creditsText, durationText, recordOf, problemText, runFailed, runOk, runText, runnerOf, statusLine, statusOf, localTriggerPhrase, weekHealth, withoutFence, type Entry } from "./logic.js";
import { act, api, closePage, removeWithUndo, setPage, useOnChanged } from "./store.js";
import { LinkButton, MoreMenu, StatusDot, useCopied } from "./ui.js";
import { Attachments, ScriptSection } from "./Extras.js";

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return <div className="flex gap-3 py-1 text-xs"><dt className="w-24 shrink-0 text-muted">{label}</dt><dd className="min-w-0 flex-1 break-words">{children}</dd></div>;
}

/** One run: "today 9:00 AM · Done: Drafted a follow-up". Opens its chat when it has one. */
export function RunLine({ run, view, timeZone, now }: { run: AutomationRun; view: CrewView; timeZone: string; now: number }) {
  const t = useT();
  const when = formatInstant(run.startedAt ?? run.dueAt, timeZone, now);
  const tone = runFailed(run) ? "text-danger" : runOk(run) ? "text-ink" : "text-muted";
  const extra = [run.cause !== "schedule" && !run.retriedAfter ? byCause(run.cause) : "",
    run.retriedAfter ? t(run.retriedAfter === "rate-limit" ? "automations.run.retriedRate" : "automations.run.retriedStall") : "", run.cause === "late" ? t("automations.run.late", { time: formatInstant(run.dueAt, timeZone, now) }) : "",
    run.events && run.events > 1 ? t("automations.run.appEvents", { count: run.events }) : "", run.startedAt && run.endedAt ? durationText(run.endedAt - run.startedAt) : "",
    run.credits ? creditsText(run.credits) : ""].filter(Boolean).join(" · ");
  // GP-20: a run that finished in the last day and was not read in its chat yet.
  const unseen = !run.seen && !!run.endedAt && run.conversationId && now - run.endedAt < 86_400_000 && run.status !== "skipped" && run.status !== "missed";
  const body = <>
    <span className="flex w-28 shrink-0 items-center gap-1 text-muted">{unseen && <i className="size-1.5 shrink-0 rounded-full bg-accent" role="img" aria-label={t("automations.run.unseen")} />}{when}</span>
    <span className={`min-w-0 flex-1 ${tone}`}><span className="line-clamp-2">{runText(run)}</span>{extra && <span className="block text-meta text-muted">{extra}</span>}
      {run.scriptOutput && <span className="block truncate font-mono text-meta text-muted" title={run.scriptOutput}>{run.scriptOutput}</span>}</span>
  </>;
  const live = run.status === "running" || run.status === "queued";
  return <div className="flex items-start gap-1">
    {run.conversationId
      ? <button type="button" className="flex min-w-0 flex-1 gap-2 rounded-control px-1.5 py-1.5 text-start text-xs hover:bg-hover" onClick={() => { view.select(run.chat); closePage(); }}>{body}</button>
      : <div className="flex min-w-0 flex-1 gap-2 px-1.5 py-1.5 text-xs" title={t("automations.run.noConversation")}>{body}</div>}
    {live && <LinkButton onClick={() => void act(() => api.stopRun(run.id)).catch((error) => view.report(problemText(error)))}>{t("autoChat.stop")}</LinkButton>}
  </div>;
}

function WebhookCard({ entry, snapshot, report }: { entry: Entry; snapshot: AutomationsSnapshot; report: (problem: string) => void }) {
  const t = useT();
  const hook = entry.webhook!;
  const [copied, copy] = useCopied();
  const [calls, setCalls] = useState<WebhookCall[] | null>(null);
  const [shown, setShown] = useState(10);
  const [confirm, setConfirm] = useState(false);
  const [note, setNote] = useState("");
  // B1: the secret is shown masked, with Show and Copy; Replace swaps in the new one.
  const [secret, setSecret] = useState<string | null>(null);
  const [reveal, setReveal] = useState(false);
  useOnChanged(() => { void api.calls(entry.id).then(setCalls, () => setCalls([])); }, [entry.id, hook.token]);
  useOnChanged(() => { void api.secret(entry.id).then(setSecret, () => setSecret(null)); }, [entry.id, hook.token]);
  const address = snapshot.webhookBase ? `${snapshot.webhookBase}/hooks/${hook.token}` : null;
  const run = (work: () => Promise<void>) => void work().catch((error) => report(problemText(error)));
  const hookMenu: MenuEntry[] = [
    { id: "test", label: t("automations.panel.sendTest"), run: () => run(async () => { const call = await act(() => api.testWebhook(entry.id)); setNote(t("automations.panel.testNote", { result: callText(call) })); }) },
    { id: "replace", label: t("automations.panel.replaceAddress"), danger: true, run: () => setConfirm(true) },
  ];
  return <section aria-label={t("automations.panel.webAddress")} className="flex flex-col gap-2">
    <h3 className="text-xs font-semibold text-muted">{t("automations.panel.webAddress")}</h3>
    {address ? <div className="flex items-center gap-1">
      <input readOnly value={address} aria-label={t("automations.panel.webAddress")} onFocus={(event) => event.currentTarget.select()}
        className="h-8 min-w-0 flex-1 truncate rounded-control border border-line bg-surface-subtle px-2 font-mono text-[12px] text-ink-soft outline-none focus-visible:border-line-focus" />
      <IconButton label={copied === "address" ? t("automations.copied") : t("automations.copyAddress")} icon={copied === "address" ? <Check size={15} /> : <Copy size={15} />} onClick={() => run(() => copy("address", address))} />
      <MoreMenu label={t("automations.more")} entries={hookMenu} />
    </div>
      : <p className="text-xs text-danger">{snapshot.webhookProblem ?? t("automations.panel.listenerStarting")}</p>}
    {address && secret !== null && <h3 className="mt-1 text-xs font-semibold text-muted">{t("automations.panel.secret")}</h3>}
    {address && secret !== null && <div className="flex items-center gap-1">
      <input readOnly type={reveal ? "text" : "password"} value={secret} aria-label={t("automations.panel.secret")} onFocus={(event) => event.currentTarget.select()}
        className="h-8 min-w-0 flex-1 truncate rounded-control border border-line bg-surface-subtle px-2 font-mono text-[12px] text-ink-soft outline-none focus-visible:border-line-focus" />
      <IconButton label={reveal ? t("automations.panel.hideSecret") : t("automations.panel.showSecret")} icon={reveal ? <EyeOff size={15} /> : <Eye size={15} />} onClick={() => setReveal(!reveal)} />
      <IconButton label={copied === "secret" ? t("automations.copied") : t("automations.panel.copySecret")} icon={copied === "secret" ? <Check size={15} /> : <Copy size={15} />} onClick={() => run(() => copy("secret", secret))} />
    </div>}
    {address && secret !== null && <p className="text-meta text-muted">{t("automations.panel.bearerHelp")}</p>}
    {confirm && <p className="flex flex-wrap items-center gap-2 text-xs">{t("automations.panel.replaceWarning")}
      <LinkButton tone="danger" onClick={() => run(async () => { const next = await act(() => api.rotateSecret(entry.id)); setConfirm(false); setSecret(next); await copy("secret", next); setNote(t("automations.panel.replaced")); })}>{t("automations.panel.replace")}</LinkButton>
      <LinkButton onClick={() => setConfirm(false)}>{t("common.cancel")}</LinkButton></p>}
    {note && <p role="status" className="text-xs text-muted">{note}</p>}
    {(hook.eventTypes.length > 0 || hook.payloadFilters?.length) && <p className="text-xs text-muted">{[hook.eventTypes.length > 0 ? t("automations.panel.onlyAccepts", { types: hook.eventTypes.join(", ") }) : "",
      ...(hook.payloadFilters ?? []).map((filter) => t("automations.panel.onlyWhen", { path: filter.path, value: filter.equals }))].filter(Boolean).join(" ")}</p>}
    {hook.lastBody && <div className="text-xs"><p className="mb-1 text-muted">{t("automations.panel.lastReceived", { time: hook.lastReceivedAt ? formatInstant(hook.lastReceivedAt, snapshot.timeZone, snapshot.now) : "" })}</p>
      <pre className="max-h-32 overflow-auto whitespace-pre-wrap break-all rounded-control bg-surface-subtle p-2 font-mono text-meta">{hook.lastBody}</pre></div>}
    <section aria-label={t("automations.panel.recentCalls")} className="mt-2 flex flex-col">
    <h3 className="mb-1 text-xs font-semibold text-muted">{t("automations.panel.recentCalls")}</h3>
    {calls === null ? <p className="text-xs text-muted">{t("autoChat.loading")}</p> : !calls.length ? <p className="text-xs text-muted">{t("automations.panel.nothingArrived")}</p> : <>
      {calls.slice(0, shown).map((call) => <details key={call.id} className="text-xs">
        <summary className="flex cursor-pointer gap-2 rounded-control px-1.5 py-1 hover:bg-hover">
          <span className="w-28 shrink-0 text-muted">{formatInstant(call.at, snapshot.timeZone, snapshot.now)}</span>
          <span className={call.outcome === "accepted" ? "" : "text-danger"}>{callText(call)}</span><span className="ms-auto text-muted">{call.status}</span>
        </summary>
        {call.preview ? <pre className="mx-1.5 mb-1 max-h-32 overflow-auto whitespace-pre-wrap break-all font-mono text-meta text-muted">{call.preview}</pre> : null}
      </details>)}
      {calls.length > shown && <LinkButton onClick={() => setShown(shown + 10)}>{t("automations.more")}</LinkButton>}
    </>}
    </section>
  </section>;
}

/** GP-20: where an event routine's event can be sent from outside: its loopback address and the events secret. */
function EventCard({ entry, snapshot, report }: { entry: Entry; snapshot: AutomationsSnapshot; report: (problem: string) => void }) {
  const t = useT();
  const [copied, copy] = useCopied();
  const [secret, setSecret] = useState<string | null>(null);
  const [reveal, setReveal] = useState(false);
  useOnChanged(() => { void api.eventsSecret().then(setSecret, () => setSecret(null)); }, [entry.id]);
  const address = snapshot.webhookBase && entry.eventName ? `${snapshot.webhookBase}/events/${entry.eventName}` : null;
  const run = (work: () => Promise<void>) => void work().catch((error) => report(problemText(error)));
  if (!address) return null;
  const field = "h-8 min-w-0 flex-1 truncate rounded-control border border-line bg-surface-subtle px-2 font-mono text-[12px] text-ink-soft outline-none focus-visible:border-line-focus";
  return <section aria-label={t("automations.panel.eventAddress")} className="flex flex-col gap-2">
    <h3 className="text-xs font-semibold text-muted">{t("automations.panel.eventAddress")}</h3>
    <div className="flex items-center gap-1">
      <input readOnly value={address} aria-label={t("automations.panel.eventAddress")} onFocus={(event) => event.currentTarget.select()} className={field} />
      <IconButton label={copied === "address" ? t("automations.copied") : t("automations.copyAddress")} icon={copied === "address" ? <Check size={15} /> : <Copy size={15} />} onClick={() => run(() => copy("address", address))} />
    </div>
    {secret !== null && <div className="flex items-center gap-1">
      <input readOnly type={reveal ? "text" : "password"} value={secret} aria-label={t("automations.panel.secret")} className={field} />
      <IconButton label={reveal ? t("automations.panel.hideSecret") : t("automations.panel.showSecret")} icon={reveal ? <EyeOff size={15} /> : <Eye size={15} />} onClick={() => setReveal(!reveal)} />
      <IconButton label={copied === "secret" ? t("automations.copied") : t("automations.panel.copySecret")} icon={copied === "secret" ? <Check size={15} /> : <Copy size={15} />} onClick={() => run(() => copy("secret", secret))} />
    </div>}
    <p className="text-meta text-muted">{t("automations.panel.eventHelp")}</p>
  </section>;
}

/** A-1049: the changes the last polls found; batched ones rode along with another run. */
function AppEvents({ entry, snapshot }: { entry: Entry; snapshot: AutomationsSnapshot }) {
  const t = useT();
  const [shown, setShown] = useState(6);
  const events = snapshot.appEvents.filter((event) => event.automationId === entry.id).sort((a, b) => b.at - a.at);
  return <section aria-label={t("automations.panel.recentEvents")} className="flex flex-col text-xs">
    <h3 className="mb-1 font-semibold text-muted">{t("automations.panel.recentEvents")}</h3>
    {events.length ? events.slice(0, shown).map((event) => <div key={event.id} className="flex gap-2 px-1.5 py-1">
      <span className="w-28 shrink-0 text-muted">{formatInstant(event.at, snapshot.timeZone, snapshot.now)}</span>
      <span className="min-w-0 flex-1 truncate" title={withoutFence(event.preview)}>{withoutFence(event.preview)}</span>
      <span className="shrink-0 text-muted">{event.batched ? t("automations.panel.addedToRun") : event.runId ? t("automations.panel.startedRun") : t("automations.run.skipped")}</span>
    </div>) : <p className="text-muted">{t(entry.app?.lastDigest ? "automations.panel.nothingNew" : "automations.panel.waitingFirst")}</p>}
    {events.length > shown && <LinkButton onClick={() => setShown(shown + 10)}>{t("automations.more")}</LinkButton>}
  </section>;
}

export function AutomationPanel({ entry, snapshot, view, readOnly }: { entry: Entry; snapshot: AutomationsSnapshot; view: CrewView; readOnly: boolean }) {
  const t = useT();
  const [shown, setShown] = useState(10);
  const { timeZone, now } = snapshot;
  const runs = snapshot.runs.filter((run) => run.automationId === entry.id).sort((a, b) => (b.startedAt ?? b.dueAt) - (a.startedAt ?? a.dueAt));
  const runner = runnerOf(view.roster, entry.chat);
  const health = weekHealth(runs, now);
  // A-1124: runs the app kept from starting (a paused or capped bot), since the last real run.
  const held = heldSummary(snapshot.runs.filter((run) => run.automationId === entry.id), timeZone, now);
  const report = (error: unknown) => view.report(problemText(error));
  const waitingReview = statusOf(entry) === "running" && view.reviews.find((review) => review.conversationId === recordOf(view.roster, entry.chat)?.conversationId);
  const close = () => setPage({ panel: null });
  const liveRun = runs.find((run) => run.status === "running");
  return <>
  {/* Under 970px the panel floats over the list or grid; the scrim closes it. */}
  <div aria-hidden="true" className="absolute inset-0 z-10 hidden bg-scrim max-[970px]:block" onClick={close} />
  <aside aria-label={entry.name} className="flex h-full w-[380px] max-w-full shrink-0 flex-col border-s border-line bg-background max-[970px]:absolute max-[970px]:inset-y-0 max-[970px]:end-0 max-[970px]:z-10 max-[970px]:shadow-overlay">
    {/* The list row's title; When and Who below say the rest, in the viewer's local time (S33). */}
    <header className="flex items-start gap-2 border-b border-line px-5 py-4">
      <h2 className="line-clamp-2 min-w-0 flex-1 text-heading font-semibold tracking-[-0.01em]">{entry.name}</h2>
      <IconButton className="-me-2 -mt-0.5" label={t("automations.panel.closeDetails")} icon={<X size={16} />} onClick={close} />
    </header>
    <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-5 py-4">
      <div className="flex items-start gap-2 text-xs"><StatusDot status={statusOf(entry)} /><span className={`leading-[18px] ${entry.needs ? "text-warning" : ""}`}>{statusLine(entry, timeZone, now)}</span></div>
      {waitingReview && <p className="text-xs">{t("automations.panel.waitingApproval", { tool: waitingReview.tool })} <LinkButton tone="accent" onClick={() => { view.select(entry.chat); closePage(); }}>{t("automations.fix.approval")}</LinkButton>
        {/* GP-19: or end the run that waits, without answering. */}
        {liveRun && <LinkButton tone="danger" onClick={() => void act(() => api.stopRun(liveRun.id)).catch(report)}>{t("automations.panel.cancelRun")}</LinkButton>}</p>}
      <dl>
        <Row label={t("automations.panel.when")}>{localTriggerPhrase(entry, timeZone, now)}</Row>
        <Row label={t("automations.panel.who")}>{chatName(view.roster, entry.chat)}{runner && <span className="text-muted"> · <ModelName id={entry.model ?? runner.model} /></span>}</Row>
        <Row label={t("automations.panel.does")}><span className="whitespace-pre-wrap">{entry.instructions}</span></Row>
        {/* Every time here is the viewer's own (S33); the zone the schedule keeps is set and shown in the editor. */}
        {entry.kind === "app" && entry.app && <Row label={t("automations.panel.checks")}>{t("automations.panel.checksText", { app: entry.app.connectorName, tool: entry.app.tool, count: entry.app.everyMinutes })}
          <span className="block text-muted">{entry.app.lastPolledAt ? t("automations.panel.lastChecked", { time: formatInstant(entry.app.lastPolledAt, timeZone, now) }) : t("automations.panel.waitingFirstLine")}
            {/* GP-58: check the app now instead of waiting for the next poll. */}
            {!readOnly && <> <LinkButton onClick={() => void act(() => api.syncNow(entry.id)).catch(report)}>{t("automations.panel.checkNow")}</LinkButton></>}</span></Row>}
        <Row label={t("automations.panel.ifStill")}>{t(entry.overlap === "skip" ? "automations.panel.skipNew" : "automations.editor.runAfter")}</Row>
        <Row label={t("automations.panel.stopsAfter")}>{t("automations.panel.minutes", { count: entry.timeoutMinutes })}{entry.durationMinutes ? <span className="text-muted"> · {t("automations.panel.takesAbout", { count: entry.durationMinutes })}</span> : null}</Row>
        {entry.goal && <Row label={t("automations.panel.worksUntilDone")}>{t("automations.panel.budget", { turns: entry.goal.maxTurns, credits: entry.goal.maxCredits, minutes: entry.goal.maxMinutes })}</Row>}
        {entry.retryAt && entry.retryAt > now && <Row label={t("automations.panel.retry")}>{formatInstant(entry.retryAt, timeZone, now)}{entry.failures > 0 ? <span className="text-muted"> · {t("automations.panel.failedTimes", { count: entry.failures })}</span> : null}</Row>}
        {entry.deliver === "inbox" && <Row label={t("automations.panel.results")}>{t("automations.editor.deliverInbox")}</Row>}
        {(entry.continuity || entry.runOnStartup) && <Row label={t("automations.panel.also")}>{[entry.continuity && t("automations.panel.remembers"), entry.runOnStartup && t("automations.panel.runsAtStartup")].filter(Boolean).join(" · ")}</Row>}
      </dl>
      {entry.script && <ScriptSection entry={entry} readOnly={readOnly} />}
      {entry.kind === "app" && <AppEvents entry={entry} snapshot={snapshot} />}
      <Attachments entry={entry} disabled={readOnly} />
      {entry.kind === "event" && <EventCard entry={entry} snapshot={snapshot} report={(problem) => view.report(problem)} />}
      {entry.kind === "webhook" && entry.webhook && <WebhookCard entry={entry} snapshot={snapshot} report={(problem) => view.report(problem)} />}
      <section aria-label={t("automations.panel.recentRuns")} className="flex flex-col">
        <div className="mb-1 flex items-baseline gap-2"><h3 className="text-xs font-semibold text-muted">{t("automations.panel.recentRuns")}</h3>
          {runs.length > 0 && <LinkButton onClick={() => setPage({ view: "runs", runsOf: entry.id, panel: null })}>{t("automations.panel.allRuns")}</LinkButton>}</div>
        {health && <p className="mb-1 text-meta text-muted">{health}</p>}
        {held && <p role="status" className="mb-1 text-meta text-danger">{held}</p>}
        {runs.length ? runs.slice(0, shown).map((run) => <RunLine key={run.id} run={run} view={view} timeZone={timeZone} now={now} />) : <p className="text-xs text-muted">{t("automations.panel.noRunsYet")}</p>}
        {runs.length > shown && <LinkButton onClick={() => setShown(shown + 10)}>{t("automations.more")}</LinkButton>}
      </section>
    </div>
    <footer className="flex items-center gap-2 border-t border-line px-5 py-3">
      <Button size="sm" variant="primary" icon={<Play size={14} />} disabled={readOnly} onClick={() => void act(() => api.runNow(entry.id)).catch(report)}>{t("automations.runNow")}</Button>
      <Button size="sm" icon={entry.enabled ? <Pause size={14} /> : <Play size={14} />} disabled={readOnly} onClick={() => void act(() => api.setEnabled(entry.id, !entry.enabled)).catch(report)}>
        {entry.enabled ? t("automations.pause") : t("automations.resume")}</Button>
      <Button size="sm" icon={<Pencil size={14} />} disabled={readOnly} onClick={() => setPage({ editing: { kind: "editor", id: entry.id } })}>{t("common.edit")}</Button>
      <span className="ms-auto" />
      <MoreMenu label={t("automations.more")} entries={[{ id: "delete", label: t("automations.delete"), danger: true, disabled: readOnly, run: () => void removeWithUndo(entry.id, entry.name).catch(report) }]} />
    </footer>
  </aside>
  </>;
}
