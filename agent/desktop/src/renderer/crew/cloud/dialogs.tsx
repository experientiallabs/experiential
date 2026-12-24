/** A cloud session's dialogs: schedule, usage, rename. Both variants open them from the session's menu. */
import { useEffect, useMemo, useState } from "react";
import type { CloudAgent, CloudUsage, CloudUsageWindow } from "../../../cloud-types.js";
import { Button, Credits, Dialog as UiDialog, Segmented, Switch } from "../../ui/index.js";
import { ScheduleFields } from "../automations/AutomationEditor.js";
import { formFor, type ScheduleForm } from "../automations/schedule-form.js";
import { areaClass, Dialog, Field, fieldClass } from "../automations/ui.js";
import { useT } from "../locales/use-locale.js";
import { CLOUD_REPEATS, cloudProblem, formOfSchedule, lastRunLine, scheduleBody } from "./model.js";
import { idleLine, priceLine, whenText } from "./parts.js";
import { cloudCall, cloudSnapshot, CloudError, rememberAgent } from "./store.js";

const localZone = () => Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
/** A refusal thrown from a dialog's submit shows as the line the dialog footer prints. */
const readable = (error: unknown) => error instanceof CloudError ? new Error(cloudProblem(error.failure).text) : error;

/** The schedule a new form starts from: weekdays at nine in this computer's zone. */
export function freshScheduleForm(now = Date.now()): ScheduleForm {
  return { ...formFor(undefined, localZone(), now), repeat: "weekdays", time: "09:00" };
}

/** The Repeat fields on Crew's own automation editor, limited to what the cloud scheduler runs. */
export function CloudScheduleFields({ form, set, timeZone, setTimeZone }: { form: ScheduleForm; set(change: Partial<ScheduleForm>): void; timeZone: string; setTimeZone(zone: string): void }) {
  const now = useMemo(() => Date.now(), []);
  return <ScheduleFields form={form} set={set} timeZone={timeZone} setTimeZone={setTimeZone} now={now} repeats={CLOUD_REPEATS} cloud />;
}

export function ScheduleDialog({ agent, close }: { agent: CloudAgent; close(): void }) {
  const t = useT();
  const initial = useMemo(() => {
    const base = freshScheduleForm();
    if (!agent.schedule) return { form: base, timeZone: localZone(), prompt: "", enabled: true };
    const read = formOfSchedule(agent.schedule, base);
    return { form: read.form, timeZone: read.timeZone ?? localZone(), prompt: agent.schedule.prompt, enabled: agent.schedule.enabled };
  }, [agent.agentId]);
  const [form, setForm] = useState(initial.form);
  const [timeZone, setTimeZone] = useState(initial.timeZone);
  const [prompt, setPrompt] = useState(initial.prompt);
  const [enabled, setEnabled] = useState(initial.enabled);
  const [busy, setBusy] = useState(false);
  const limits = cloudSnapshot().capabilities?.limits?.scheduleIntervalSeconds;
  async function save(schedule: ReturnType<typeof scheduleBody> | null) {
    setBusy(true);
    try { rememberAgent(await cloudCall(window.desktop.cloud.update(agent.agentId, { schedule }))); close(); }
    catch (error) { throw readable(error); }
    finally { setBusy(false); }
  }
  const schedule = agent.schedule;
  return <Dialog title={t("cloud.schedule.title", { name: agent.name })} close={close} action={t("common.save")} busy={busy} dirty
    submit={async () => {
      if (!prompt.trim()) throw new Error(t("cloud.schedule.needsPrompt"));
      await save(scheduleBody(form, timeZone, prompt.trim(), enabled, limits));
    }}
    footer={schedule && <button type="button" className="me-auto text-xs text-danger hover:underline" onClick={() => void save(null).catch(() => {})}>{t("cloud.schedule.remove")}</button>}>
    {schedule && <div className="flex flex-col gap-1 text-xs text-muted" data-testid="cloud-schedule-status">
      <span>{schedule.nextAt ? t("cloud.schedule.next", { when: whenText(schedule.nextAt) }) : t("cloud.schedule.noNext")}</span>
      {schedule.lastRun && <span data-cloud-outcome={schedule.lastRun.outcome}>{lastRunLine(schedule.lastRun, whenText(schedule.lastRun.at))}</span>}
    </div>}
    <Field label={t("cloud.schedule.prompt")}>
      <textarea className={areaClass()} rows={3} value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder={t("cloud.schedule.promptPlaceholder")} />
    </Field>
    <CloudScheduleFields form={form} set={(change) => setForm((current) => ({ ...current, ...change }))} timeZone={timeZone} setTimeZone={setTimeZone} />
    {(() => { const line = [idleLine(cloudSnapshot().capabilities?.idleStopSeconds), priceLine(cloudSnapshot().capabilities?.pricePerMinuteCredits)].filter(Boolean).join(" · ");
      return line && <p className="text-xs text-muted" data-testid="cloud-schedule-cost">{line}</p>; })()}
    <label className="flex items-center justify-between gap-3 text-[13px]"><span>{t("cloud.schedule.enabled")}</span>
      <Switch checked={enabled} onChange={(event) => setEnabled(event.target.checked)} label={t("cloud.schedule.enabled")} /></label>
  </Dialog>;
}

export function RenameDialog({ agent, close, renamed }: { agent: CloudAgent; close(): void; renamed?(name: string): void }) {
  const t = useT();
  const [name, setName] = useState(agent.name);
  const max = cloudSnapshot().capabilities?.limits?.nameChars ?? 80;
  return <Dialog title={t("cloud.rename.title")} close={close} action={t("common.save")} dirty={name !== agent.name}
    submit={async () => {
      const next = name.replace(/\s+/g, " ").trim();
      if (!next) throw new Error(t("cloud.create.needsName"));
      try { rememberAgent(await cloudCall(window.desktop.cloud.update(agent.agentId, { name: next }))); }
      catch (error) { throw readable(error); }
      renamed?.(next);
      close();
    }}>
    <Field label={t("cloud.create.name")}><input className={fieldClass} value={name} maxLength={max} autoFocus onChange={(event) => setName(event.target.value)} /></Field>
  </Dialog>;
}

const WINDOWS: readonly CloudUsageWindow[] = ["24h", "7d", "30d"];

export function UsageDialog({ agent, close }: { agent: CloudAgent; close(): void }) {
  const t = useT();
  const [window_, setWindow] = useState<CloudUsageWindow>("30d");
  const [usage, setUsage] = useState<CloudUsage | null>(null);
  const [problem, setProblem] = useState<CloudError | null>(null);
  useEffect(() => {
    let current = true;
    setUsage(null); setProblem(null);
    cloudCall(window.desktop.cloud.usage(agent.agentId, window_)).then((value) => { if (current) setUsage(value); }, (error: CloudError) => { if (current) setProblem(error); });
    return () => { current = false; };
  }, [agent.agentId, window_]);
  const total = usage ? usage.container.credits + (usage.tokens?.credits ?? 0) : 0;
  const row = (label: string, value: React.ReactNode, detail?: string) => <div className="flex items-baseline gap-3 py-2">
    <span className="min-w-0 flex-1 text-[13px]">{label}{detail && <span className="ms-2 text-xs text-muted">{detail}</span>}</span>
    <span className="text-[13px] tabular-nums">{value}</span>
  </div>;
  // A read-only page: one Done, no Cancel.
  return <UiDialog title={t("cloud.usage.title", { name: agent.name })} onClose={close} footer={<Button variant="primary" onClick={close}>{t("cloud.usage.done")}</Button>}>
    <div className="flex flex-col gap-4">
    <Segmented<CloudUsageWindow> label={t("cloud.usage.window")} value={window_} onChange={setWindow} options={WINDOWS.map((value) => ({ value, label: t(`cloud.usage.window.${value}`) }))} />
    {problem ? <p role="alert" className="text-xs text-danger">{cloudProblem(problem.failure).text}</p>
      : !usage ? <p className="text-xs text-muted" role="status">{t("cloud.usage.loading")}</p>
      : <div className="divide-y divide-line" data-testid="cloud-usage">
        {row(t("cloud.usage.container"), <Credits credits={usage.container.credits} />, t("cloud.usage.minutes", { count: usage.container.billedMinutes }))}
        {row(t("cloud.usage.model"), usage.tokens ? <Credits credits={usage.tokens.credits} /> : t("cloud.usage.unavailable"),
          usage.tokens ? t("cloud.usage.requests", { count: usage.tokens.requests }) : undefined)}
        {row(t("cloud.usage.total"), <strong className="font-semibold"><Credits credits={total} /></strong>)}
      </div>}
    </div>
  </UiDialog>;
}
