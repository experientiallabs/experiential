/** The draft review: inputs, which steps to keep (with what each needs), details, the outcome, Save. */
import { useState, type FormEvent } from "react";
import { ChevronRight } from "lucide-react";
import { Button, Checkbox, Dialog } from "../../ui/index.js";
import { Field, fieldClass } from "../automations/ui.js";
import { withDependents } from "../../../main/crew/workflows/draft.js";
import { actionLine, INPUT_NAME, slugify } from "../../../main/crew/workflows/format.js";
import { LIMITS, timeoutOf, type DraftStep, type Step, type Value, type WorkflowDraft, type WorkflowInput } from "../../../main/crew/workflows/types.js";
import { t, useT } from "../locales/use-locale.js";
import { listText } from "../automations/logic.js";
import { JudgementTag, stepsText } from "./ui.js";

const shown = (value: Value) => typeof value === "string" ? value : "$arg" in value ? `{${value.$arg}}` : `{${t("automations.workflows.outputOf", { step: `${value.$step}${value.path ? `.${value.path}` : ""}` })}}`;

/** What a step does, in full: its command, arguments, address, content or instruction. */
export function stepDetail(step: Step): string {
  switch (step.kind) {
    case "shell": return `${step.cwd ? `cd ${step.cwd}\n` : ""}${step.command}`;
    case "app": return `${step.tool}\n${Object.entries(step.args).map(([key, value]) => `${key}: ${shown(value)}`).join("\n")}`;
    case "browser": return shown(step.url);
    case "file": return `${shown(step.path)}\n\n${shown(step.content)}`;
    case "ai": return step.instruction;
    case "decide": return `${step.question}\n${step.cases.map((item) => `- ${item.name}`).join("\n")}`;
    case "delegate": return step.tasks.map((task) => `${task.bot}: ${task.task}`).join("\n\n");
    case "program": return `${step.file} (${step.language})\n\n${step.source}`;
    case "computer": return step.actions.map((action, index) => `${index + 1}. ${actionLine(action)}`).join("\n");
  }
}

/** "4 steps · repeats exactly", "· the bot redoes it with judgement", or "· 3 exact, 1 by judgement". */
export function countLine(steps: readonly Pick<Step, "judgement">[]): string {
  const judged = steps.filter((step) => step.judgement).length;
  const exact = steps.length - judged;
  const how = !judged ? t("automations.workflows.exact") : !exact ? t("automations.workflows.judged") : t("automations.workflows.mixed", { exact, judged });
  return t("automations.workflows.countLine", { steps: stepsText(steps.length), how });
}

/** Unchecking a step drops the steps that use its output; checking one brings back what it needs. */
export function toggleKept(steps: readonly DraftStep[], skipped: ReadonlySet<string>, id: string): Set<string> {
  if (!skipped.has(id)) return withDependents(steps, [...skipped, id]);
  const next = new Set(skipped);
  const restore = (target: string) => {
    next.delete(target);
    for (const need of steps.find((item) => item.step.id === target)?.needs ?? []) if (next.has(need)) restore(need);
  };
  restore(id);
  return next;
}

/** The short name a summary makes, as the host derives it. */
export const derivedName = (summary: string, fallback: string) => slugify(summary.split(" ").slice(0, 5).join(" ")) || fallback;

function StepItem({ item, kept, toggle, limit, setLimit }: { item: DraftStep; kept: boolean; toggle: () => void; limit: number | undefined; setLimit: (seconds: number) => void }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const { step } = item;
  const meta = [
    item.who?.map((person) => person.role ? `${person.name} · ${person.role}` : person.name).join(", "),
    item.tries > 1 ? t("automations.workflows.tries", { count: item.tries }) : "",
  ].filter(Boolean).join(" · ");
  return <li className="py-1.5">
    <div className="flex items-center gap-2">
      <Checkbox className="shrink-0" checked={kept} onChange={toggle} label={<span className="sr-only">{t("automations.workflows.keep", { label: step.label })}</span>} />
      <button type="button" className="flex min-w-0 flex-1 items-center gap-2 rounded-control px-1 py-0.5 text-start hover:bg-hover" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span className={`min-w-0 flex-1 truncate text-[13px] ${kept ? step.judgement ? "text-ink-soft" : "" : "text-muted line-through"}`}>{step.label}</span>
        {step.judgement && <JudgementTag />}
        <ChevronRight size={13} className={`shrink-0 text-muted transition-transform ${open ? "rotate-(--disclosure-turn)" : ""}`} />
      </button>
    </div>
    {meta && <p className="ms-6 truncate text-xs text-muted">{meta}</p>}
    {/* S13: the step's facts as a two-column grid in an unrounded group with a rule at its start; the full step text in a disclosure. */}
    {open && <div className="ms-6 mt-1.5 border-s border-line ps-3 text-xs">
      <dl className="grid grid-cols-[max-content_minmax(0,1fr)] items-baseline gap-x-3 gap-y-1.5">
        {item.output && <><dt className="text-muted">{t("automations.workflows.cameBack")}</dt><dd className={`max-h-24 overflow-auto whitespace-pre-wrap break-words ${item.failed ? "text-danger" : ""}`}>{item.output}</dd></>}
        {step.check?.words && <><dt className="text-muted">{t("automations.workflows.doneWhen")}</dt><dd>{step.check.words}</dd></>}
        {!step.judgement && limit !== undefined && <><dt className="text-muted">{t("automations.workflows.timeLimit")}</dt>
          <dd className="flex items-center gap-2"><input type="number" aria-label={t("automations.workflows.timeLimitOf", { label: step.label })} min={LIMITS.minTimeoutSeconds} max={LIMITS.maxTimeoutSeconds} step={5} value={limit}
            onChange={(event) => setLimit(Number(event.target.value))} className={`${fieldClass} h-7! w-20!`} /><span className="text-muted">{t("automations.workflows.secondsUnit")}</span></dd></>}
      </dl>
      {step.judgement && <p className="mt-1.5 text-muted">{t("automations.workflows.nextTimeJudgement")}</p>}
      {!!item.needs.length && <p className="mt-1.5 text-muted">{t("automations.workflows.usesResult", { steps: listText(item.needs) })}</p>}
      <details className="mt-1.5"><summary className="cursor-pointer text-muted hover:text-ink">{t("automations.workflows.viewStep")}</summary>
        <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap break-all font-mono text-[12px] leading-[18px] text-ink-soft">{stepDetail(step)}</pre></details>
    </div>}
  </li>;
}

export function DraftDialog({ draft, summary, close, save }: {
  draft: WorkflowDraft; summary: string; close: () => void;
  save: (choices: { summary: string; name?: string; skip: string[]; inputs: WorkflowInput[]; timeouts: Record<string, number> }) => Promise<void>;
}) {
  const t = useT();
  const [text, setText] = useState(summary);
  const [name, setName] = useState("");
  const [inputs, setInputs] = useState<WorkflowInput[]>(draft.inputs);
  const [skipped, setSkipped] = useState<Set<string>>(new Set());
  const [advanced, setAdvanced] = useState(false);
  const [timeouts, setTimeouts] = useState<Record<string, number>>({});
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const kept = draft.steps.filter((item) => !skipped.has(item.step.id));
  const badInput = inputs.find((input) => !INPUT_NAME.test(input.name));
  const badLimit = Object.values(timeouts).some((value) => !Number.isInteger(value) || value < LIMITS.minTimeoutSeconds || value > LIMITS.maxTimeoutSeconds);

  async function submit(_event: FormEvent) {
    if (badInput || badLimit || !kept.length) return;
    setBusy(true);
    setProblem("");
    try {
      await save({ summary: text.trim() || summary, ...(name.trim() ? { name: slugify(name) } : {}), skip: [...skipped], inputs, timeouts });
      close();
    } catch (error) {
      setProblem((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "") || t("automations.workflows.saveFailed"));
    } finally { setBusy(false); }
  }

  return <Dialog title={t("automations.workflows.saveAs")} onClose={close} onSubmit={(event) => void submit(event)} dirty
    footer={<>
      {problem && <p role="alert" className="me-auto min-w-0 text-xs text-danger">{problem}</p>}
      <Button onClick={close}>{t("common.cancel")}</Button>
      <Button type="submit" variant="primary" disabled={busy || !kept.length || !!badInput || badLimit}>{t("common.save")}</Button>
    </>}>
    <div className="flex flex-col gap-4">
      <Field label={t("automations.workflows.summary")}><input className={fieldClass} value={text} maxLength={LIMITS.summaryLength} onChange={(event) => setText(event.target.value)} /></Field>
      <button type="button" className="-mt-2 flex w-fit items-center gap-1 rounded-control text-xs text-muted hover:text-ink" aria-expanded={advanced} onClick={() => setAdvanced(!advanced)}>
        <ChevronRight size={12} className={`transition-transform ${advanced ? "rotate-(--disclosure-turn)" : ""}`} />{t("automations.workflows.advanced")}</button>
      {advanced && <Field label={t("automations.editor.name")}><input className={`${fieldClass} font-mono text-[12px]`} value={name} placeholder={derivedName(text, draft.name)} maxLength={LIMITS.nameLength}
        onChange={(event) => setName(event.target.value.toLowerCase().replace(/[^a-z0-9-]/g, "-"))} /></Field>}
      {inputs.length > 0 && <div className="flex flex-col gap-1.5"><span className="text-xs font-medium text-ink-soft">{t("automations.workflows.inputs")}</span>
        <div className="grid grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-2">
          {inputs.map((input, index) => [
            <input key={`n${index}`} aria-label={t("automations.workflows.inputName")} className={`${fieldClass} font-mono text-[12px]`} value={input.name} maxLength={LIMITS.inputName}
              onChange={(event) => setInputs(inputs.map((item, at) => at === index ? { ...item, name: event.target.value.toLowerCase().replace(/[^a-z0-9_]/g, "_") } : item))} />,
            <input key={`v${index}`} aria-label={t("automations.workflows.savedValue", { name: input.name })} className={fieldClass} value={input.default ?? ""} maxLength={LIMITS.inputValue}
              onChange={(event) => setInputs(inputs.map((item, at) => at === index ? { ...item, default: event.target.value } : item))} />,
          ])}
        </div>
        {badInput && <span role="alert" className="text-xs text-danger">{t("automations.workflows.badInput")}</span>}
      </div>}
      <div className="flex flex-col gap-1.5">
        <span className="flex items-baseline justify-between gap-3 text-xs"><span className="font-medium text-ink-soft">{t("automations.workflows.stepsLabel")}</span><span className="text-muted">{countLine(kept.map((item) => item.step))}</span></span>
        <ul className="max-h-[40vh] overflow-auto">
          {draft.steps.map((item) => <StepItem key={item.step.id} item={item} kept={!skipped.has(item.step.id)} toggle={() => setSkipped(toggleKept(draft.steps, skipped, item.step.id))}
            limit={timeouts[item.step.id] ?? timeoutOf(item.step)} setLimit={(seconds) => setTimeouts({ ...timeouts, [item.step.id]: seconds })} />)}
        </ul>
      </div>
      {draft.outcome && <details className="text-xs">
        <summary className="cursor-pointer truncate font-semibold">{t("automations.workflows.outcome")}<span className="font-normal text-muted"> · {draft.outcome.split("\n")[0]}</span></summary>
        <p className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words text-ink-soft">{draft.outcome}</p>
      </details>}
      {badLimit && <p role="alert" className="text-xs text-danger">{t("automations.workflows.badLimit", { min: LIMITS.minTimeoutSeconds, max: LIMITS.maxTimeoutSeconds })}</p>}
    </div>
  </Dialog>;
}
