/** "Set it up yourself": one dialog for a schedule, a webhook or an app event, plus the common fields. */
import { useEffect, useMemo, useState } from "react";
import type { CrewChat, CrewRoster } from "../../../shared.js";
import { DEFAULT_GOAL_BUDGET, type AppEventSource, type Automation, type AutomationDraft, type AutomationKind, type GoalBudget, type OverlapPolicy } from "../../../main/crew/automations/types.js";
import { describeSchedule, formatInstant } from "../../../main/crew/automations/schedule.js";
import { ModelPicker, useModelName } from "../../components/ModelPicker.js";
import type { DesktopModel, PromotionStatus } from "../../../shared.js";
import { currentLocale, useT } from "../locales/use-locale.js";
import { Attachments, ScriptFields, scriptForm, type ScriptForm } from "./Extras.js";
import { BudgetFields, boundedBudget } from "./Goals.js";
import { appEventChoices } from "./app-catalog.js";
import { chatChoices, parseArgs, problemText, runnerOf } from "./logic.js";
import { REPEATS, formFor, repeatLabel, preview, scheduleOf, timeZones, type Repeat, type ScheduleForm } from "./schedule-form.js";
import { act, api, setPage } from "./store.js";
import { webhookDraft, WebhookFields, webhookForm, type WebhookForm } from "./WebhookFields.js";
import { areaClass, ChatSelect, Dialog, Field, fieldClass, Segmented, Switch } from "./ui.js";
import { DateTimeField, Select } from "../../ui/index.js";

const KINDS = ["schedule", "webhook", "app", "event", "arrival"] as const;
/** A weekday's short name in the window's language (0 = Sunday; 2024-01-07 was a Sunday). */
const weekdayShort = (day: number) => new Intl.DateTimeFormat(currentLocale(), { weekday: "short", timeZone: "UTC" }).format(Date.UTC(2024, 0, 7 + day));
const DAY_ORDER = [1, 2, 3, 4, 5, 6, 0];

/**
 * The schedule's fields. `repeats` narrows the Repeat choices and `cloud` draws them for a cloud
 * session's schedule (an interval repeats from when it last ran: no start, window or days; no
 * placement line).
 */
export function ScheduleFields({ form, set, timeZone, setTimeZone, now, repeats = REPEATS, cloud = false }: { form: ScheduleForm; set: (change: Partial<ScheduleForm>) => void; timeZone: string; setTimeZone: (zone: string) => void; now: number;
  repeats?: readonly Repeat[]; cloud?: boolean }) {
  const t = useT();
  const zones = useMemo(() => timeZones(timeZone), [timeZone]);
  let checked: { text: string; next: number[] } | { error: string };
  try { const schedule = scheduleOf(form, timeZone, now); checked = { text: describeSchedule(schedule, timeZone), next: preview(schedule, timeZone, now) }; }
  catch (error) { checked = { error: problemText(error) }; }
  const needsDate = form.repeat === "once" || (form.repeat === "interval" && !cloud) || form.repeat === "yearly";
  const intervalExtras = form.repeat === "interval" && !cloud;
  const timeLabel = t(form.repeat === "interval" ? "automations.editor.startingAt" : "automations.editor.time");
  const dateLabel = t(form.repeat === "yearly" ? "automations.editor.dateEachYear" : form.repeat === "interval" ? "automations.editor.firstDay" : "automations.editor.date");
  return <>
    <div className="flex flex-wrap gap-3">
      <Field label={t("automations.editor.repeat")}><Select label={t("automations.editor.repeat")} value={form.repeat} onChange={(repeat) => set({ repeat })}
        options={repeats.map((repeat) => ({ value: repeat, label: repeatLabel(repeat) }))} /></Field>
      {form.repeat === "interval" && <Field label={t("automations.editor.everyMinutes")}><input type="number" className={fieldClass} min={cloud ? 1 : 5} max={10080} value={form.everyMinutes} onChange={(event) => set({ everyMinutes: Number(event.target.value) })} /></Field>}
      {form.repeat !== "cron" && (form.repeat !== "interval" || !cloud) && <Field label={timeLabel}><DateTimeField mode="time" label={timeLabel} value={form.time} onChange={(time) => set({ time })} /></Field>}
      {/* GP-58: "Last day" is the 31st, which every month runs on its own last day. */}
      {form.repeat === "monthly" && <Field label={t("automations.editor.monthDay")}><Select label={t("automations.editor.monthDay")} value={String(form.monthDay)} onChange={(value) => set({ monthDay: Number(value) })}
        options={[...Array.from({ length: 30 }, (_, index) => ({ value: String(index + 1), label: String(index + 1) })), { value: "31", label: t("automations.editor.lastDay") }]} /></Field>}
      {intervalExtras && <Field label={t("automations.editor.until")}><input type="time" className={fieldClass} value={form.until} aria-label={t("automations.editor.until")} onChange={(event) => set({ until: event.target.value })} /></Field>}
      {needsDate && <Field label={dateLabel}><DateTimeField mode="date" label={dateLabel} value={form.date} onChange={(date) => set({ date })} /></Field>}
    </div>
    {intervalExtras && <fieldset><legend className="mb-1.5 text-xs font-medium text-ink-soft">{t("automations.editor.onDays")}</legend>
      <div className="flex flex-wrap gap-1">{DAY_ORDER.map((day) => {
        const on = form.intervalDays.includes(day);
        return <button key={day} type="button" aria-pressed={on} onClick={() => set({ intervalDays: on ? form.intervalDays.filter((entry) => entry !== day) : [...form.intervalDays, day] })}
          className={`h-8 w-11 rounded-control border text-xs ${on ? "border-accent bg-accent-soft font-medium text-accent" : "border-line-strong text-muted hover:bg-hover hover:text-ink"}`}>{weekdayShort(day)}</button>;
      })}</div></fieldset>}
    {form.repeat === "weekly" && <fieldset><legend className="mb-1.5 text-xs font-medium text-ink-soft">{t("automations.editor.days")}</legend>
      <div className="flex flex-wrap gap-1">{DAY_ORDER.map((day) => {
        const on = form.days.includes(day);
        return <button key={day} type="button" aria-pressed={on} onClick={() => set({ days: on ? form.days.filter((entry) => entry !== day) : [...form.days, day] })}
          className={`h-8 w-11 rounded-control border text-xs ${on ? "border-accent bg-accent-soft font-medium text-accent" : "border-line-strong text-muted hover:bg-hover hover:text-ink"}`}>{weekdayShort(day)}</button>;
      })}</div></fieldset>}
    {form.repeat === "cron" && <Field label={t("automations.editor.cron")}><input className={`${fieldClass} font-mono text-[12px]`} value={form.cron} spellCheck={false} onChange={(event) => set({ cron: event.target.value })} placeholder="0 9 * * 1-5" /></Field>}
    <Field label={t("automations.editor.timeZone")}><Select label={t("automations.editor.timeZone")} value={timeZone} onChange={setTimeZone} options={zones.map((zone) => ({ value: zone, label: zone }))} /></Field>
    {cloud && form.repeat === "interval" ? null : "error" in checked ? <p role="alert" className="text-xs text-danger">{checked.error}</p>
      : <p className="text-xs text-muted"><span className="font-medium text-ink">{checked.text}</span>{checked.next.length > 0 && ` · ${t("automations.editor.nextRuns", { times: checked.next.map((at) => formatInstant(at, timeZone, now)).join(", ") })}`}</p>}
    {/* GP-19: where and when it can run, in one line. */}
    {!cloud && <p data-placement-note className="text-xs text-muted">{t("automations.editor.placementNote")}</p>}
  </>;
}

interface AppForm { connectorId: string; tool: string; args: string; everyMinutes: number; connectionId: string; accountLabel: string }

/** A-1082: which account of the app the routine checks, when the bot holds several (or the chosen one left). */
function AccountField({ connector, source, set }: { connector: AppEventSource; source: AppForm; set: (change: Partial<AppForm>) => void }) {
  const t = useT();
  const gone = source.connectionId !== "" && !connector.accounts.some((entry) => entry.connectionId === source.connectionId);
  if (connector.accounts.length < 2 && !gone) return null;
  return <Field label={t("autoChat.account")} hint={t("autoChat.accountHint", { app: connector.connectorName })}>
    <Select label={t("autoChat.account")} value={source.connectionId} onChange={(connectionId) => set({ connectionId,
      accountLabel: connector.accounts.find((entry) => entry.connectionId === connectionId)?.label ?? "" })}
      options={[{ value: "", label: connector.accounts[0] ? t("autoChat.accountAutomaticNamed", { label: connector.accounts[0].label }) : t("autoChat.accountAutomatic") },
        ...connector.accounts.map((entry) => ({ value: entry.connectionId, label: entry.label })),
        ...(gone ? [{ value: source.connectionId, label: t("autoChat.accountMissing", { label: source.accountLabel || source.connectionId }) }] : [])]} /></Field>;
}

function AppFields({ chat, source, set }: { chat: CrewChat | null; source: AppForm; set: (change: Partial<AppForm>) => void }) {
  const t = useT();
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
  // GP-58: the connector's message and calendar tools are offered as events in words, with no arguments to write.
  const events = connector ? appEventChoices(connector.tools) : [];
  const pickFirst = (entry: AppEventSource) => { const event = appEventChoices(entry.tools)[0]; return event ? { tool: event.tool, args: "{}" } : { tool: entry.tools[0]?.name ?? "" }; };
  useEffect(() => {
    if (sources?.length && !connector) set({ connectorId: sources[0]!.connectorId, ...pickFirst(sources[0]!) });
  }, [sources, connector]);
  const chosenEvent = events.find((event) => event.tool === source.tool && source.args.replace(/\s/g, "") === "{}");
  const pick = chosenEvent ? `event:${chosenEvent.kind}` : source.tool;
  if (problem) return <p role="alert" className="text-xs text-danger">{problem}</p>;
  if (!sources) return <p className="text-xs text-muted">{t("automations.editor.readingApps")}</p>;
  if (!sources.length) return <p className="text-xs text-muted">{t("automations.editor.noApps")}</p>;
  return <>
    <div className="flex flex-wrap gap-3">
      <Field label={t("automations.editor.app")}><Select label={t("automations.editor.app")} value={source.connectorId}
        onChange={(connectorId) => { const entry = sources.find((item) => item.connectorId === connectorId); set({ connectorId, ...(entry ? pickFirst(entry) : { tool: "" }), connectionId: "", accountLabel: "" }); }}
        options={sources.map((entry) => ({ value: entry.connectorId, label: entry.connectorName }))} /></Field>
      <Field label={t("automations.editor.whatToCheck")}><Select label={t("automations.editor.whatToCheck")} value={pick}
        onChange={(value) => { const event = events.find((item) => `event:${item.kind}` === value); set(event ? { tool: event.tool, args: "{}" } : { tool: value }); }}
        options={[...events.map((event) => ({ value: `event:${event.kind}`, label: t(event.kind === "new-message" ? "automations.app.newMessage" : "automations.app.newEvent") })),
          ...(connector?.tools ?? []).map((tool) => ({ value: tool.name, label: tool.name, ...(tool.description ? { hint: tool.description } : {}) }))]} /></Field>
      <Field label={t("automations.editor.everyMinutes")}><input type="number" className={fieldClass} min={15} max={1440} value={source.everyMinutes} onChange={(event) => set({ everyMinutes: Number(event.target.value) })} /></Field>
      {connector && <AccountField connector={connector} source={source} set={set} />}
    </div>
    {!chosenEvent && <Field label={t("automations.editor.arguments")} hint={connector?.tools.find((tool) => tool.name === source.tool)?.description}>
      <textarea className={`${areaClass(true)} min-h-[72px]`} spellCheck={false} value={source.args} onChange={(event) => set({ args: event.target.value })} /></Field>}
  </>;
}

export interface EditorPreset { chat?: CrewChat; at?: number; kind?: AutomationKind }

export function AutomationEditor({ automation, preset, roster, viewerZone, now, close, models = [], promotionStatus = "ready" }: {
  automation: Automation | null; preset?: EditorPreset; roster: CrewRoster; viewerZone: string; now: number; close: () => void;
  /** GP-58: the models a routine may run on instead of its bot's. */
  models?: DesktopModel[]; promotionStatus?: PromotionStatus;
}) {
  const t = useT();
  const modelName = useModelName();
  const first = chatChoices(roster)[0]?.chat ?? null;
  const [kind, setKind] = useState<AutomationKind>(automation?.kind ?? preset?.kind ?? "schedule");
  const [chat, setChat] = useState<CrewChat | null>(automation?.chat ?? preset?.chat ?? first);
  const [name, setName] = useState(automation?.name ?? "");
  const [instructions, setInstructions] = useState(automation?.instructions ?? "");
  const [timeZone, setTimeZone] = useState(automation?.timeZone ?? viewerZone);
  const [form, setForm] = useState<ScheduleForm>(() => formFor(automation?.schedule, automation?.timeZone ?? viewerZone, now, preset?.at));
  const [hook, setHook] = useState<WebhookForm>(() => webhookForm(automation?.webhook));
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
  const [model, setModel] = useState(automation?.model ?? "");
  const [computer, setComputer] = useState<"" | "mac" | "sandbox">(automation?.computer ?? "");
  const [deliver, setDeliver] = useState<"chat" | "inbox">(automation?.deliver ?? "chat");
  const [eventName, setEventName] = useState(automation?.eventName ?? "");
  const [idleHours, setIdleHours] = useState(automation?.arrival?.idleHours ?? 4);
  const [busy, setBusy] = useState(false);
  const runner = chat ? runnerOf(roster, chat) : undefined;

  async function submit() {
    if (!chat) throw new Error(t("automations.editor.chooseWho"));
    const draft: AutomationDraft = { kind, name: name.trim(), instructions: instructions.trim(), chat, timeZone, overlap, continuity, runOnStartup, timeoutMinutes,
      durationMinutes: Math.max(5, Math.min(240, Math.round(durationMinutes))), goal: goalOn ? boundedBudget(budget) : null, model: chat?.kind === "bot" && model ? model : null, deliver, computer: computer || null,
      script: script.on ? { source: script.source, tools: script.tools, args: parseArgs(script.args) } : null };
    if (script.on && !script.source.trim()) throw new Error(t("automations.editor.writeProgram"));
    if (kind === "schedule") draft.schedule = scheduleOf(form, timeZone, Date.now());
    if (kind === "webhook") draft.webhook = webhookDraft(hook);
    if (kind === "event") draft.eventName = eventName.trim();
    if (kind === "arrival") draft.arrival = { idleHours: Math.max(1, Math.min(24, Math.round(idleHours))) };
    if (kind === "app") {
      let args: Record<string, unknown>;
      try { args = JSON.parse(app.args || "{}") as Record<string, unknown>; } catch { throw new Error(t("automations.editor.argsNotJson")); }
      if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error(t("automations.editor.argsNotObject"));
      if (!app.connectorId || !app.tool) throw new Error(t("automations.editor.chooseApp"));
      draft.app = { connectorId: app.connectorId, tool: app.tool, args, everyMinutes: Math.max(15, app.everyMinutes),
        connectionId: app.connectionId || null, ...(app.connectionId && app.accountLabel ? { accountLabel: app.accountLabel } : {}) };
    }
    setBusy(true);
    try {
      const saved = await act(() => api.save(automation?.id ?? null, draft));
      setPage({ panel: saved.id, editing: null });
    } finally { setBusy(false); }
  }

  return <Dialog title={automation ? t("automations.editor.editNamed", { name: automation.name }) : t("automations.newAutomation")} action={t(automation ? "common.save" : "automations.editor.create")} close={close} submit={submit} busy={busy} wide dirty={!automation && (!!name.trim() || !!instructions.trim())}>
    {!automation && <Segmented<AutomationKind> className="self-start" label={t("automations.editor.starts")} value={kind} options={KINDS.map((value) => ({ value, label: t(`automations.kind.${value}`) }))} onChange={setKind} />}
    <Field label={t("automations.editor.name")}><input className={fieldClass} value={name} maxLength={80} required autoFocus onChange={(event) => setName(event.target.value)} placeholder={t("automations.editor.namePlaceholder")} /></Field>
    {kind === "schedule" && <ScheduleFields form={form} set={(change) => setForm((current) => ({ ...current, ...change }))} timeZone={timeZone} setTimeZone={setTimeZone} now={now} />}
    {kind === "webhook" && <WebhookFields value={hook} onChange={setHook} />}
    {kind === "event" && <Field className="max-w-[320px]" label={t("automations.editor.eventName")}><input className={`${fieldClass} font-mono text-[12px]`} value={eventName} maxLength={64}
      onChange={(event) => setEventName(event.target.value)} /></Field>}
    {kind === "arrival" && <Field className="max-w-[220px]" label={t("automations.editor.awayHours")}><input type="number" className={fieldClass} min={1} max={24} value={idleHours} onChange={(event) => setIdleHours(Number(event.target.value))} /></Field>}
    {kind === "app" && <AppFields chat={chat} source={app} set={(change) => setApp((current) => ({ ...current, ...change }))} />}
    <Field label={t("automations.editor.does")}><textarea className={`${areaClass()} min-h-[96px]`} required maxLength={4000} value={instructions} onChange={(event) => setInstructions(event.target.value)} placeholder={t("automations.editor.doesPlaceholder")} /></Field>
    <div className="flex flex-col gap-1.5"><span className="text-xs font-medium text-ink-soft">{t("automations.editor.who")}</span>
      <span className="flex items-center gap-3"><ChatSelect roster={roster} label={t("automations.editor.who")} value={chat} onChange={setChat} />
        {runner && (!models.length || chat?.kind !== "bot") && <span className="min-w-0 truncate text-xs text-muted" title={runner.model}>{t("automations.editor.runsOn", { model: modelName(runner.model) })}</span>}</span>
    </div>
    {/* A channel's rounds answer on each member's own model, so a model choice is a bot routine's. */}
    {runner && models.length > 0 && chat?.kind === "bot" && <div className="flex flex-col gap-1.5"><span className="text-xs font-medium text-ink-soft">{t("chatui.composer.model")}</span>
      <ModelPicker models={models} promotionStatus={promotionStatus} value={model} onChange={setModel} disabled={false} label={t("chatui.composer.model")}
        inherit={{ label: t("chatui.composer.botModel", { name: chatChoices(roster).find((choice) => choice.chat.kind === chat?.kind && choice.chat.id === chat?.id)?.name ?? "" }), model: runner.model }} /></div>}
    <details className="text-[13px]" open={!!automation}>
      <summary className="cursor-pointer py-1 text-xs font-semibold">{t("automations.editor.options")}</summary>
      <div className="mt-3 flex flex-col gap-4">
        <div className="flex flex-wrap gap-3">
          <Field label={t("automations.editor.computer")}><Select<"" | "mac" | "sandbox"> label={t("automations.editor.computer")} value={computer} onChange={setComputer}
            options={[{ value: "", label: t("automations.editor.computerAny") }, { value: "mac", label: t("automations.editor.computerMac") }, { value: "sandbox", label: t("automations.editor.computerSandbox") }]} /></Field>
          <Field label={t("automations.editor.resultsGo")}><Select<"chat" | "inbox"> label={t("automations.editor.resultsGo")} value={deliver} onChange={setDeliver}
            options={[{ value: "chat", label: t("automations.editor.deliverChat") }, { value: "inbox", label: t("automations.editor.deliverInbox") }]} /></Field>
          <Field label={t("automations.editor.ifStillWorking")}><Select<OverlapPolicy> label={t("automations.editor.ifStillWorking")} value={overlap} onChange={setOverlap}
            options={[{ value: "skip" as OverlapPolicy, label: t("automations.editor.skipThis") }, { value: "queue" as OverlapPolicy, label: t("automations.editor.runAfter") }]} /></Field>
          <Field label={t("automations.editor.stopAfter")}><input type="number" className={fieldClass} min={1} max={240} value={timeoutMinutes} onChange={(event) => setTimeoutMinutes(Number(event.target.value))} /></Field>
          <Field label={t("automations.editor.takesAbout")}><input type="number" className={fieldClass} min={5} max={240} step={5} value={durationMinutes} onChange={(event) => setDurationMinutes(Number(event.target.value))} /></Field>
        </div>
        {([[t("automations.editor.remember"), continuity, setContinuity], [t("automations.editor.runOnStartup"), runOnStartup, setRunOnStartup], [t("autoChat.workUntilDone"), goalOn, setGoalOn]] as const)
          .map(([label, on, set]) => <label key={label} className="flex items-center justify-between gap-3"><span>{label}</span><Switch checked={on} label={label} onChange={set} /></label>)}
        {goalOn && <BudgetFields value={budget} onChange={setBudget} />}
      </div>
    </details>
    <ScriptFields value={script} onChange={setScript} />
    {automation && <Attachments entry={automation} />}
  </Dialog>;
}
