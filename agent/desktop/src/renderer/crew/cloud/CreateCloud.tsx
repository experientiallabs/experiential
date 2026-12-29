/** "New cloud session": a name, what it should do, when it runs, and its model (the recommended one first). */
import { useEffect, useState } from "react";
import { recommendedModel } from "../../../../../src/platform/cloud-agents-types.js";
import type { CloudAgent, CreateCloudAgent } from "../../../cloud-types.js";
import { Button, Dialog as UiDialog, Segmented, Select } from "../../ui/index.js";
import { areaClass, Dialog, Field, fieldClass } from "../automations/ui.js";
import { useT } from "../locales/use-locale.js";
import { CloudScheduleFields, freshScheduleForm } from "./dialogs.js";
import { cloudProblem, scheduleBody } from "./model.js";
import { idleLine, priceLine } from "./parts.js";
import { cloudCall, CloudError, loadCloud, rememberAgent, useCloudStore } from "./store.js";

export type CloudRunMode = "demand" | "always" | "scheduled";
const MODES: readonly CloudRunMode[] = ["demand", "always", "scheduled"];

export interface CloudDraft {
  name?: string;
  model?: string;
  instructions?: string;
  memory?: string;
  /** Sent as the first turn (what Move to cloud carries over), since the API cannot seed a conversation yet. */
  firstMessage?: string;
}

export function CreateCloudDialog({ close, created, draft = {}, title, action }: {
  close(): void;
  created(agent: CloudAgent, runId: string | null): void | Promise<void>;
  draft?: CloudDraft;
  title?: string;
  action?: string;
}) {
  const t = useT();
  const store = useCloudStore();
  const models = store.models ?? [];
  const [name, setName] = useState(draft.name ?? "");
  const [task, setTask] = useState(draft.instructions ?? "");
  const [mode, setMode] = useState<CloudRunMode>("demand");
  const [model, setModel] = useState<string>(draft.model ?? "");
  const [form, setForm] = useState(freshScheduleForm);
  const [timeZone, setTimeZone] = useState(() => Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC");
  const [busy, setBusy] = useState(false);
  const limits = store.capabilities?.limits;
  useEffect(() => { if (store.models === null) void loadCloud(true); }, []);
  // The model preset: the bot's own when the agent may run it, else the catalog's recommended one.
  useEffect(() => {
    if (models.some((entry) => entry.slug === model)) return;
    const preset = recommendedModel(models);
    if (preset) setModel(preset.slug);
  }, [models.length]);
  async function submit() {
    const cleanName = name.replace(/\s+/g, " ").trim();
    if (!cleanName) throw new Error(t("cloud.create.needsName"));
    if (!model) throw new Error(t("cloud.create.needsModel"));
    const instructions = task.trim();
    if (mode === "scheduled" && !instructions) throw new Error(t("cloud.create.needsTask"));
    const body: CreateCloudAgent = { name: cleanName, model,
      ...instructions ? { instructions } : {}, ...draft.memory?.trim() ? { memory: draft.memory } : {},
      ...mode === "always" ? { keepOn: true } : {},
      ...mode === "scheduled" ? { schedule: scheduleBody(form, timeZone, instructions, true, limits?.scheduleIntervalSeconds) } : {} };
    setBusy(true);
    try {
      const answer = await cloudCall(window.desktop.cloud.create(body, draft.firstMessage));
      rememberAgent(answer.agent);
      await created(answer.agent, answer.runId);
    } catch (error) {
      if (error instanceof CloudError && error.code === "verification_required") { void loadCloud(true); return; }
      throw error instanceof CloudError ? new Error(cloudProblem(error.failure).text) : error;
    } finally { setBusy(false); }
  }
  // What the choice costs and when it sleeps, in one line, from the platform's own numbers.
  const runsLine = [mode === "always" ? t("cloud.idle.never") : idleLine(store.capabilities?.idleStopSeconds), priceLine(store.capabilities?.pricePerMinuteCredits)]
    .filter(Boolean).join(" · ");
  const blocked = store.capabilities?.canCreate === false && store.capabilities.createBlockedReason
    ? cloudProblem({ code: store.capabilities.createBlockedReason, status: 403, message: "" }).text : null;
  // A card verification stands in the way: one step, then the form once the window comes back verified.
  if (store.capabilities?.verificationRequired) return <VerifyStep close={close} />;
  return <Dialog title={title ?? t("cloud.create.title")} close={close} action={action ?? t("cloud.create.action")} busy={busy || !!blocked} dirty={!!name || !!task} submit={submit}>
    {blocked && <p role="alert" className="text-xs text-danger" data-cloud-problem={store.capabilities?.createBlockedReason}>{blocked}</p>}
    <Field label={t("cloud.create.name")}><input className={fieldClass} value={name} autoFocus maxLength={limits?.nameChars ?? 80} placeholder={t("cloud.create.namePlaceholder")} onChange={(event) => setName(event.target.value)} /></Field>
    <Field label={t("cloud.create.task")}>
      <textarea className={areaClass()} rows={4} value={task} maxLength={limits?.instructionsChars ?? 20_000} placeholder={t("cloud.create.taskPlaceholder")} onChange={(event) => setTask(event.target.value)} />
    </Field>
    {/* Not a Field: its <label> would name (and click) the first segment instead of the group. */}
    {/* What a choice costs and when it sleeps: in the tooltip, not a line under it. */}
    <div className="flex min-w-0 flex-col gap-1.5" data-testid="cloud-runs-line" title={runsLine || undefined}>
      <span className="text-xs font-medium text-ink-soft" aria-hidden="true">{t("cloud.create.runs")}</span>
      <Segmented<CloudRunMode> label={t("cloud.create.runs")} value={mode} onChange={setMode} options={MODES.map((value) => ({ value, label: t(`cloud.create.mode.${value}`) }))} />
    </div>
    {mode === "scheduled" && <CloudScheduleFields form={form} set={(change) => setForm((current) => ({ ...current, ...change }))} timeZone={timeZone} setTimeZone={setTimeZone} />}
    <Field label={t("cloud.create.model")}>
      <Select label={t("cloud.create.model")} value={model || null} placeholder={t(store.modelsFailed ? "cloud.create.modelsFailed" : "cloud.create.loadingModels")} disabled={!models.length}
        onChange={setModel} options={models.map((entry) => ({ value: entry.slug, label: entry.name }))} />
    </Field>
  </Dialog>;
}

/** "Verify a card to create cloud agents.": opens the platform's card verification, and reads again when the window returns. */
function VerifyStep({ close }: { close(): void }) {
  const t = useT();
  useEffect(() => {
    const again = () => void loadCloud(true);
    window.addEventListener("focus", again);
    return () => window.removeEventListener("focus", again);
  }, []);
  return <UiDialog title={t("cloud.verify.title")} onClose={close} footer={<>
    <Button onClick={close}>{t("common.cancel")}</Button>
    <Button variant="primary" data-testid="cloud-verify" onClick={() => void window.desktop.cloud.openVerification()}>{t("cloud.verify.action")}</Button>
  </>}><span /></UiDialog>;
}
