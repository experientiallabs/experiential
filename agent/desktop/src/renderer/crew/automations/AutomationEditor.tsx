/** "Set it up yourself": one dialog for a schedule, a webhook or an app event, plus the common fields. */
import { useEffect, useMemo, useState } from "react";
import type { CrewChat, CrewRoster } from "../../../shared.js";
import { DEFAULT_GOAL_BUDGET, type AppEventSource, type Automation, type AutomationDraft, type AutomationKind, type GoalBudget, type OverlapPolicy } from "../../../main/crew/automations/types.js";
import { WEEKDAY_NAMES, describeSchedule, formatInstant } from "../../../main/crew/automations/schedule.js";
import { useModelName } from "../../components/ModelPicker.js";
import { useT } from "../locales/use-locale.js";
import { Attachments, ScriptFields, scriptForm, type ScriptForm } from "./Extras.js";
import { BudgetFields, boundedBudget } from "./Goals.js";
import { chatChoices, parseArgs, problemText, runnerOf } from "./logic.js";
import { REPEATS, formFor, preview, scheduleOf, timeZones, type ScheduleForm } from "./schedule-form.js";
import { act, api, setPage } from "./store.js";
import { ChatSelect, Dialog, Segmented, Switch } from "./ui.js";

const KINDS = [{ value: "schedule", label: "Schedule" }, { value: "webhook", label: "Webhook" }, { value: "app", label: "App event" }] as const;
const DAY_ORDER = [1, 2, 3, 4, 5, 6, 0];

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return <label className="crew-field min-w-0 flex-1">{label}{children}{hint && <span className="crew-field-hint">{hint}</span>}</label>;
}

function ScheduleFields({ form, set, timeZone, setTimeZone, now }: { form: ScheduleForm; set: (change: Partial<ScheduleForm>) => void; timeZone: string; setTimeZone: (zone: string) => void; now: number }) {
  const zones = useMemo(() => timeZones(timeZone), [timeZone]);
  let checked: { text: string; next: number[] } | { error: string };
  try { const schedule = scheduleOf(form, timeZone, now); checked = { text: describeSchedule(schedule, timeZone), next: preview(schedule, timeZone, now) }; }
  catch (error) { checked = { error: problemText(error) }; }
  const needsDate = form.repeat === "once" || form.repeat === "interval" || form.repeat === "yearly";
  return <>
    <div className="flex flex-wrap gap-3">
      <Field label="Repeat"><select value={form.repeat} onChange={(event) => set({ repeat: event.target.value as ScheduleForm["repeat"] })}>
        {REPEATS.map((repeat) => <option key={repeat.value} value={repeat.value}>{repeat.label}</option>)}</select></Field>
      {form.repeat === "interval" && <Field label="Every (minutes)"><input type="number" min={5} max={10080} value={form.everyMinutes} onChange={(event) => set({ everyMinutes: Number(event.target.value) })} /></Field>}
      {form.repeat !== "cron" && <Field label={form.repeat === "interval" ? "Starting at" : "Time"}><input type="time" required value={form.time} onChange={(event) => set({ time: event.target.value })} /></Field>}
      {form.repeat === "monthly" && <Field label="Day of the month"><input type="number" min={1} max={31} value={form.monthDay} onChange={(event) => set({ monthDay: Number(event.target.value) })} /></Field>}
      {needsDate && <Field label={form.repeat === "yearly" ? "Date each year" : form.repeat === "interval" ? "First day" : "Date"}>
        <input type="date" required value={form.date} onChange={(event) => set({ date: event.target.value })} /></Field>}
    </div>
    {form.repeat === "weekly" && <fieldset className="crew-field"><legend className="mb-1.5">Days</legend>
      <div className="flex flex-wrap gap-1">{DAY_ORDER.map((day) => {
        const on = form.days.includes(day);
        return <button key={day} type="button" aria-pressed={on} onClick={() => set({ days: on ? form.days.filter((entry) => entry !== day) : [...form.days, day] })}
          className={`h-8 w-11 rounded-md border text-xs font-normal ${on ? "border-accent bg-accent-soft text-accent" : "border-line-strong text-muted hover:text-ink"}`}>{WEEKDAY_NAMES[day]!.slice(0, 3)}</button>;
      })}</div></fieldset>}
    {form.repeat === "cron" && <Field label="Cron (minute hour day month weekday)"><input className="font-mono!" value={form.cron} spellCheck={false} onChange={(event) => set({ cron: event.target.value })} placeholder="0 9 * * 1-5" /></Field>}
    <Field label="Time zone"><select value={timeZone} onChange={(event) => setTimeZone(event.target.value)}>{zones.map((zone) => <option key={zone} value={zone}>{zone}</option>)}</select></Field>
    {"error" in checked ? <p role="alert" className="text-xs text-danger">{checked.error}</p>
      : <p className="text-xs text-muted"><span className="font-medium text-ink">{checked.text}</span>{checked.next.length > 0 && ` · next ${checked.next.map((at) => formatInstant(at, timeZone, now)).join(", ")}`}</p>}
  </>;
}

interface AppForm { connectorId: string; tool: string; args: string; everyMinutes: number; connectionId: string; accountLabel: string }

/** A-1082: which account of the app the routine checks, when the bot holds several (or the chosen one left). */
function AccountField({ connector, source, set }: { connector: AppEventSource; source: AppForm; set: (change: Partial<AppForm>) => void }) {
  const t = useT();
  const gone = source.connectionId !== "" && !connector.accounts.some((entry) => entry.connectionId === source.connectionId);
  if (connector.accounts.length < 2 && !gone) return null;
  return <Field label={t("autoChat.account")} hint={t("autoChat.accountHint", { app: connector.connectorName })}>
    <select aria-label={t("autoChat.account")} value={source.connectionId} onChange={(event) => set({ connectionId: event.target.value,
      accountLabel: connector.accounts.find((entry) => entry.connectionId === event.target.value)?.label ?? "" })}>
      <option value="">{connector.accounts[0] ? t("autoChat.accountAutomaticNamed", { label: connector.accounts[0].label }) : t("autoChat.accountAutomatic")}</option>
      {connector.accounts.map((entry) => <option key={entry.connectionId} value={entry.connectionId}>{entry.label}</option>)}
      {gone && <option value={source.connectionId}>{t("autoChat.accountMissing", { label: source.accountLabel || source.connectionId })}</option>}
    </select></Field>;
}

function AppFields({ chat, source, set }: { chat: CrewChat | null; source: AppForm; set: (change: Partial<AppForm>) => void }) {
  const [sources, setSources] = useState<AppEventSource[] | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    if (!chat) return;
    let current = true;
    setSources(null); setProblem("");
    api.appSources(chat).then((list) => { if (current) setSources(list); }, (error) => { if (current) setProblem(problemText(error)); });
    return () => { current = false; };
  }, [chat?.kind, chat?.id]);
  const connector = sources?.find((entry) => entry.connectorId === source.connectorId);
  useEffect(() => {
    if (sources?.length && !connector) set({ connectorId: sources[0]!.connectorId, tool: sources[0]!.tools[0]?.name ?? "" });
  }, [sources, connector]);
  if (problem) return <p role="alert" className="text-xs text-danger">{problem}</p>;
  if (!sources) return <p className="text-xs text-muted">Reading this bot's apps...</p>;
  if (!sources.length) return <p className="text-xs text-muted">This bot has no connected app it can check. Turn one on in its profile under Connectors.</p>;
  return <>
    <div className="flex flex-wrap gap-3">
      <Field label="App"><select value={source.connectorId} onChange={(event) => set({ connectorId: event.target.value, tool: sources.find((entry) => entry.connectorId === event.target.value)?.tools[0]?.name ?? "", connectionId: "", accountLabel: "" })}>
        {sources.map((entry) => <option key={entry.connectorId} value={entry.connectorId}>{entry.connectorName}</option>)}</select></Field>
      <Field label="What to check"><select value={source.tool} onChange={(event) => set({ tool: event.target.value })}>
        {connector?.tools.map((tool) => <option key={tool.name} value={tool.name} title={tool.description}>{tool.name}</option>)}</select></Field>
      <Field label="Every (minutes)"><input type="number" min={15} max={1440} value={source.everyMinutes} onChange={(event) => set({ everyMinutes: Number(event.target.value) })} /></Field>
      {connector && <AccountField connector={connector} source={source} set={set} />}
    </div>
    <Field label="Arguments (JSON)" hint={connector?.tools.find((tool) => tool.name === source.tool)?.description}>
      <textarea className="min-h-[72px]! font-mono!" spellCheck={false} value={source.args} onChange={(event) => set({ args: event.target.value })} /></Field>
  </>;
}

export interface EditorPreset { chat?: CrewChat; at?: number; kind?: AutomationKind }

export function AutomationEditor({ automation, preset, roster, viewerZone, now, close }: {
  automation: Automation | null; preset?: EditorPreset; roster: CrewRoster; viewerZone: string; now: number; close: () => void;
}) {
  const modelName = useModelName();
  const first = chatChoices(roster)[0]?.chat ?? null;
  const [kind, setKind] = useState<AutomationKind>(automation?.kind ?? preset?.kind ?? "schedule");
  const [chat, setChat] = useState<CrewChat | null>(automation?.chat ?? preset?.chat ?? first);
  const [name, setName] = useState(automation?.name ?? "");
  const [instructions, setInstructions] = useState(automation?.instructions ?? "");
  const [timeZone, setTimeZone] = useState(automation?.timeZone ?? viewerZone);
  const [form, setForm] = useState<ScheduleForm>(() => formFor(automation?.schedule, automation?.timeZone ?? viewerZone, now, preset?.at));
  const [hook, setHook] = useState({ eventTypes: automation?.webhook?.eventTypes.join(", ") ?? "", path: automation?.webhook?.payloadFilter?.path ?? "",
    equals: automation?.webhook?.payloadFilter?.equals ?? "", maxPending: automation?.webhook?.maxPending ?? 5 });
  const [app, setApp] = useState({ connectorId: automation?.app?.connectorId ?? "", tool: automation?.app?.tool ?? "",
    args: JSON.stringify(automation?.app?.args ?? {}, null, 2), everyMinutes: automation?.app?.everyMinutes ?? 15,
    connectionId: automation?.app?.connectionId ?? "", accountLabel: automation?.app?.accountLabel ?? "" });
  const [overlap, setOverlap] = useState<OverlapPolicy>(automation?.overlap ?? "skip");
  const [continuity, setContinuity] = useState(automation?.continuity ?? false);
  const [runOnStartup, setRunOnStartup] = useState(automation?.runOnStartup ?? false);
  const [timeoutMinutes, setTimeoutMinutes] = useState(automation?.timeoutMinutes ?? 30);
  const [durationMinutes, setDurationMinutes] = useState(automation?.durationMinutes ?? 30);
  const [goalOn, setGoalOn] = useState(!!automation?.goal);
  const [budget, setBudget] = useState<GoalBudget>(automation?.goal ?? DEFAULT_GOAL_BUDGET);
  const [script, setScript] = useState<ScriptForm>(() => scriptForm(automation?.script));
  const [busy, setBusy] = useState(false);
  const runner = chat ? runnerOf(roster, chat) : undefined;

  async function submit() {
    if (!chat) throw new Error("Choose who does it.");
    const draft: AutomationDraft = { kind, name: name.trim(), instructions: instructions.trim(), chat, timeZone, overlap, continuity, runOnStartup, timeoutMinutes,
      durationMinutes: Math.max(5, Math.min(240, Math.round(durationMinutes))), goal: goalOn ? boundedBudget(budget) : null,
      script: script.on ? { source: script.source, tools: script.tools, args: parseArgs(script.args) } : null };
    if (script.on && !script.source.trim()) throw new Error("Write the program, or turn it off.");
    if (kind === "schedule") draft.schedule = scheduleOf(form, timeZone, Date.now());
    if (kind === "webhook") draft.webhook = { eventTypes: hook.eventTypes.split(",").map((entry) => entry.trim()).filter(Boolean),
      payloadFilter: hook.path.trim() ? { path: hook.path.trim(), equals: hook.equals } : null, maxPending: hook.maxPending };
    if (kind === "app") {
      let args: Record<string, unknown>;
      try { args = JSON.parse(app.args || "{}") as Record<string, unknown>; } catch { throw new Error("The arguments are not valid JSON."); }
      if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error("The arguments must be a JSON object.");
      if (!app.connectorId || !app.tool) throw new Error("Choose an app and what to check.");
      draft.app = { connectorId: app.connectorId, tool: app.tool, args, everyMinutes: Math.max(15, app.everyMinutes),
        connectionId: app.connectionId || null, ...(app.connectionId && app.accountLabel ? { accountLabel: app.accountLabel } : {}) };
    }
    setBusy(true);
    try {
      const saved = await act(() => api.save(automation?.id ?? null, draft));
      setPage({ panel: saved.id, editing: null });
    } finally { setBusy(false); }
  }

  return <Dialog title={automation ? `Edit ${automation.name}` : "New automation"} action={automation ? "Save" : "Create"} close={close} submit={submit} busy={busy} wide>
    {!automation && <Segmented label="Starts" value={kind} options={KINDS} onChange={setKind} />}
    <Field label="Name"><input value={name} maxLength={80} required autoFocus onChange={(event) => setName(event.target.value)} placeholder="Morning inbox summary" /></Field>
    {kind === "schedule" && <ScheduleFields form={form} set={(change) => setForm((current) => ({ ...current, ...change }))} timeZone={timeZone} setTimeZone={setTimeZone} now={now} />}
    {kind === "webhook" && <>
      <Field label="Only these event types" hint="Comma separated, such as push, workflow_run. Leave empty for any.">
        <input value={hook.eventTypes} onChange={(event) => setHook({ ...hook, eventTypes: event.target.value })} placeholder="push, workflow_run" /></Field>
      <div className="flex flex-wrap gap-3">
        <Field label="Only when the body at"><input className="font-mono" value={hook.path} onChange={(event) => setHook({ ...hook, path: event.target.value })} placeholder="action" /></Field>
        <Field label="equals"><input value={hook.equals} disabled={!hook.path.trim()} onChange={(event) => setHook({ ...hook, equals: event.target.value })} placeholder="opened" /></Field>
        <Field label="Most waiting"><input type="number" min={1} max={50} value={hook.maxPending} onChange={(event) => setHook({ ...hook, maxPending: Number(event.target.value) })} /></Field>
      </div>
    </>}
    {kind === "app" && <AppFields chat={chat} source={app} set={(change) => setApp((current) => ({ ...current, ...change }))} />}
    <Field label="What it does"><textarea required maxLength={4000} value={instructions} onChange={(event) => setInstructions(event.target.value)} placeholder="Summarize my unread email and list anything that needs an answer today." /></Field>
    <div className="crew-field">Who does it
      <ChatSelect roster={roster} label="Who does it" value={chat} onChange={setChat} />
      {runner && <span className="crew-field-hint" title={runner.model}>Runs on {modelName(runner.model)}</span>}
    </div>
    <details className="text-xs" open={!!automation}>
      <summary className="cursor-pointer py-1 font-semibold">Options</summary>
      <div className="mt-3 flex flex-col gap-3">
        <div className="flex flex-wrap gap-3">
          <Field label="If the last run is still working"><select value={overlap} onChange={(event) => setOverlap(event.target.value as OverlapPolicy)}>
            <option value="skip">Skip this one</option><option value="queue">Run after it finishes</option></select></Field>
          <Field label="Stop after (minutes)"><input type="number" min={1} max={240} value={timeoutMinutes} onChange={(event) => setTimeoutMinutes(Number(event.target.value))} /></Field>
          <Field label="Takes about (minutes)"><input type="number" min={5} max={240} step={5} value={durationMinutes} onChange={(event) => setDurationMinutes(Number(event.target.value))} /></Field>
        </div>
        <label className="flex items-center gap-2"><input type="checkbox" checked={continuity} onChange={(event) => setContinuity(event.target.checked)} />Remember the last run</label>
        <label className="flex items-center gap-2"><input type="checkbox" checked={runOnStartup} onChange={(event) => setRunOnStartup(event.target.checked)} />Also run when the app starts</label>
        <label className="flex items-center gap-2"><Switch checked={goalOn} label="Work until done" onChange={setGoalOn} />Work until done</label>
        {goalOn && <BudgetFields value={budget} onChange={setBudget} />}
      </div>
    </details>
    <ScriptFields value={script} onChange={setScript} />
    {automation && <Attachments entry={automation} />}
  </Dialog>;
}
