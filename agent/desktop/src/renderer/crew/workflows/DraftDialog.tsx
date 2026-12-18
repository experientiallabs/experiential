/** The draft review: inputs, which steps to keep (with what each needs), details, the outcome, Save. */
import { useEffect, useRef, useState, type FormEvent } from "react";
import { ChevronRight, X } from "lucide-react";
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
      <input type="checkbox" checked={kept} onChange={toggle} aria-label={t("automations.workflows.keep", { label: step.label })} className="shrink-0" />
      <button type="button" className="flex min-w-0 flex-1 items-center gap-2 rounded-[6px] px-1 py-0.5 text-start hover:bg-hover" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span className={`min-w-0 flex-1 truncate text-[13px] ${kept ? step.judgement ? "text-ink-soft" : "" : "text-muted line-through"}`}>{step.label}</span>
        {step.judgement && <JudgementTag />}
        <ChevronRight size={13} className={`shrink-0 text-muted transition-transform ${open ? "rotate-90" : ""}`} />
      </button>
    </div>
    {meta && <p className="ms-6 truncate text-[11px] text-muted">{meta}</p>}
    {open && <div className="ms-6 mt-1.5 space-y-2 text-xs">
      <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-all rounded-[6px] bg-surface-subtle p-2 font-mono text-[11px]">{stepDetail(step)}</pre>
      {item.output && <div><p className="text-muted">{t("automations.workflows.cameBack")}</p><p className={`mt-0.5 max-h-24 overflow-auto whitespace-pre-wrap break-words ${item.failed ? "text-danger" : ""}`}>{item.output}</p></div>}
      {step.check?.words && <p><span className="text-muted">{t("automations.workflows.doneWhen")} </span>{step.check.words}</p>}
      {step.judgement ? <p className="text-muted">{t("automations.workflows.nextTimeJudgement")}</p>
        : limit !== undefined && <label className="flex items-center gap-2"><span className="text-muted">{t("automations.workflows.timeLimit")}</span>
          <input type="number" aria-label={t("automations.workflows.timeLimitOf", { label: step.label })} min={LIMITS.minTimeoutSeconds} max={LIMITS.maxTimeoutSeconds} step={5} value={limit}
            onChange={(event) => setLimit(Number(event.target.value))}
            className="w-20 rounded-[6px] border border-line-strong bg-surface px-2 py-1 text-xs outline-none focus:border-line-focus" /><span className="text-muted">{t("automations.workflows.secondsUnit")}</span></label>}
      {!!item.needs.length && <p className="text-muted">{t("automations.workflows.usesResult", { steps: listText(item.needs) })}</p>}
    </div>}
  </li>;
}

export function DraftDialog({ draft, summary, close, save }: {
  draft: WorkflowDraft; summary: string; close: () => void;
  save: (choices: { summary: string; name?: string; skip: string[]; inputs: WorkflowInput[]; timeouts: Record<string, number> }) => Promise<void>;
}) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const [text, setText] = useState(summary);
  const [name, setName] = useState("");
  const [inputs, setInputs] = useState<WorkflowInput[]>(draft.inputs);
  const [skipped, setSkipped] = useState<Set<string>>(new Set());
  const [advanced, setAdvanced] = useState(false);
  const [timeouts, setTimeouts] = useState<Record<string, number>>({});
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  useEffect(() => { dialog.current?.showModal(); }, []);
  const kept = draft.steps.filter((item) => !skipped.has(item.step.id));
  const badInput = inputs.find((input) => !INPUT_NAME.test(input.name));
  const badLimit = Object.values(timeouts).some((value) => !Number.isInteger(value) || value < LIMITS.minTimeoutSeconds || value > LIMITS.maxTimeoutSeconds);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (badInput || badLimit || !kept.length) return;
    setBusy(true);
    setProblem("");
    try {
      await save({ summary: text.trim() || summary, ...(name.trim() ? { name: slugify(name) } : {}), skip: [...skipped], inputs, timeouts });
      dialog.current?.close();
    } catch (error) {
      setProblem((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "") || t("automations.workflows.saveFailed"));
    } finally { setBusy(false); }
  }

  return <dialog ref={dialog} className="crew-dialog" aria-label={t("automations.workflows.saveAs")} onClose={close}>
    <form onSubmit={(event) => void submit(event)}>
      <header><h2>{t("automations.workflows.saveAs")}</h2><button type="button" className="icon-button ms-auto" aria-label={t("automations.close")} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      <div className="crew-fields">
        <label className="crew-field">{t("automations.workflows.summary")}<input value={text} maxLength={LIMITS.summaryLength} onChange={(event) => setText(event.target.value)} /></label>
        <button type="button" className="-mt-2 flex w-fit items-center gap-1 text-xs text-muted hover:text-ink" aria-expanded={advanced} onClick={() => setAdvanced(!advanced)}>
          <ChevronRight size={12} className={`transition-transform ${advanced ? "rotate-90" : ""}`} />{t("automations.workflows.advanced")}</button>
        {advanced && <label className="crew-field">{t("automations.editor.name")}<input className="font-mono" value={name} placeholder={derivedName(text, draft.name)} maxLength={LIMITS.nameLength}
          onChange={(event) => setName(event.target.value.toLowerCase().replace(/[^a-z0-9-]/g, "-"))} /></label>}
        {inputs.length > 0 && <div className="crew-field">{t("automations.workflows.inputs")}
          <div className="grid grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-2">
            {inputs.map((input, index) => [
              <input key={`n${index}`} aria-label={t("automations.workflows.inputName")} className="font-mono" value={input.name} maxLength={LIMITS.inputName}
                onChange={(event) => setInputs(inputs.map((item, at) => at === index ? { ...item, name: event.target.value.toLowerCase().replace(/[^a-z0-9_]/g, "_") } : item))} />,
              <input key={`v${index}`} aria-label={t("automations.workflows.savedValue", { name: input.name })} value={input.default ?? ""} maxLength={LIMITS.inputValue}
                onChange={(event) => setInputs(inputs.map((item, at) => at === index ? { ...item, default: event.target.value } : item))} />,
            ])}
          </div>
          {badInput && <span role="alert" className="font-normal text-danger">{t("automations.workflows.badInput")}</span>}
        </div>}
        <div className="crew-field">
          <span className="flex items-baseline justify-between">{t("automations.workflows.stepsLabel")}<span className="font-normal text-muted">{countLine(kept.map((item) => item.step))}</span></span>
          <ul className="max-h-[40vh] overflow-auto font-normal">
            {draft.steps.map((item) => <StepItem key={item.step.id} item={item} kept={!skipped.has(item.step.id)} toggle={() => setSkipped(toggleKept(draft.steps, skipped, item.step.id))}
              limit={timeouts[item.step.id] ?? timeoutOf(item.step)} setLimit={(seconds) => setTimeouts({ ...timeouts, [item.step.id]: seconds })} />)}
          </ul>
        </div>
        {draft.outcome && <details className="text-xs">
          <summary className="cursor-pointer truncate font-semibold">{t("automations.workflows.outcome")}<span className="font-normal text-muted"> · {draft.outcome.split("\n")[0]}</span></summary>
          <p className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words text-ink-soft">{draft.outcome}</p>
        </details>}
        {badLimit && <p role="alert" className="text-xs text-danger">{t("automations.workflows.badLimit", { min: LIMITS.minTimeoutSeconds, max: LIMITS.maxTimeoutSeconds })}</p>}
        {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      </div>
      <footer>
        <button type="button" className="button" onClick={() => dialog.current?.close()}>{t("common.cancel")}</button>
        <button type="submit" className="button primary" disabled={busy || !kept.length || !!badInput || badLimit}>{t("common.save")}</button>
      </footer>
    </form>
  </dialog>;
}
