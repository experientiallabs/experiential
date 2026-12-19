/**
 * The save offer under a turn: a compact row that counts the run's steps while the bot works and
 * offers "Save" once a finished run is worth saving; it unfolds into one card (title, steps,
 * "Review steps · Save"), the summary editable in place and a full review in a dialog.
 */
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Check, ChevronDown, X } from "lucide-react";
import type { RunEvent, Turn } from "../../../shared.js";
import { actionCount, classify, runSteps, toolCalls, WORTH_SAVING } from "../../../main/crew/workflows/classify.js";
import { localSummary } from "../../../main/crew/workflows/draft.js";
import { EDIT_TOOL, LIMITS, RUN_TOOL, type Step, type WorkflowDraft, type WorkflowInput } from "../../../main/crew/workflows/types.js";
import type { CrewView } from "../slots/types.js";
import { countLine, DraftDialog } from "./DraftDialog.js";
import { api, countClose, offerResting, problemText, rememberSave, resetCloses, savedRun, useWorkflows, type SavedRun } from "./store.js";
import { useT } from "../locales/use-locale.js";
import { JudgementTag, LinkButton, Marks, StateIcon, stepsText, type Mark } from "./ui.js";
import { Button, IconButton } from "../../ui/index.js";

const closed = new Set<string>();
const markOf = (step: Pick<Step, "kind"> & { app?: string }): Mark => ({ kind: step.kind, ...(step.kind === "app" && step.app ? { app: step.app } : {}) });

export function CaptureCard({ event, turn, running, view }: { event: Extract<RunEvent, { type: "run_start" }>; turn: Turn; running: boolean; view: CrewView }) {
  const t = useT();
  const { offer } = useWorkflows();
  const key = `${view.conversationId ?? ""}:${event.runId}`;
  const [open, setOpen] = useState(false);
  const [hidden, setHidden] = useState(() => closed.has(key));
  const [saved, setSaved] = useState<SavedRun | undefined>(() => savedRun(key));
  const [summary, setSummary] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<WorkflowDraft | null>(null);
  const [reviewing, setReviewing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [problem, setProblem] = useState("");
  const editor = useRef<HTMLInputElement>(null);
  const before = useRef("");

  const calls = toolCalls(turn.events);
  const live = calls.flatMap((call) => { const classified = classify(call); return classified ? [{ call, classified }] : []; });
  const steps = runSteps(calls);
  const end = turn.events.findLast((item) => item.type === "run_end");
  const complete = !running && end?.type === "run_end" && end.status === "complete";
  const worth = actionCount(steps) >= WORTH_SAVING;
  const usesWorkflow = calls.some((call) => call.name === RUN_TOOL || call.name === EDIT_TOOL);
  const ask = event.prompt;
  const line = summary ?? draft?.summary ?? localSummary(ask, steps.map((item) => item.classified.step.label ?? ""));

  // Once finished, the card shows the run as it would be saved.
  useEffect(() => {
    if (!complete || !worth || !open || draft || !view.conversationId) return;
    let live = true;
    void api.draft(view.conversationId, turn.events).then((value) => { if (live) setDraft(value); }, () => undefined);
    return () => { live = false; };
  }, [complete, worth, open, draft, view.conversationId, turn.events]);
  useEffect(() => { if (editing) editor.current?.select(); }, [editing]);

  if (!offer || hidden || usesWorkflow) return null;
  if (!saved && offerResting()) return null;
  if (running ? !live.length : !(complete && worth)) return null;

  const failed = live.some((item) => item.call.done && item.call.error);
  const count = running ? live.length : steps.length;
  const marks = (running ? live : steps).map((item) => markOf(item.classified.step as Step));

  async function getDraft(): Promise<WorkflowDraft> {
    if (draft) return draft;
    const value = await api.draft(view.conversationId ?? "", turn.events);
    setDraft(value);
    return value;
  }
  async function save(choices?: { summary: string; name?: string; skip: string[]; inputs: WorkflowInput[]; timeouts: Record<string, number> }) {
    setProblem("");
    setStatus("");
    setBusy(true);
    try {
      const value = await getDraft();
      const result = await api.save({ draft: value, summary: line, ...choices });
      const record = { name: result.name, undo: result.undo };
      rememberSave(key, record);
      setSaved(record);
      resetCloses();
    } catch (error) {
      const text = problemText(error) || t("automations.workflows.saveFailed");
      if (choices) throw new Error(text);
      setProblem(text);
    } finally { setBusy(false); }
  }
  async function undo() {
    if (!saved) return;
    try {
      await api.undo(saved.undo);
      const record = { ...saved, undone: true };
      rememberSave(key, record);
      setSaved(record);
      setStatus(t("automations.workflows.removed"));
    } catch { setStatus(t("automations.workflows.undoFailed")); }
  }
  function close() {
    closed.add(key);
    countClose();
    setHidden(true);
  }
  function editKeys(keyEvent: KeyboardEvent<HTMLInputElement>) {
    if (keyEvent.nativeEvent.isComposing) return;
    if (keyEvent.key === "Enter") { keyEvent.preventDefault(); setEditing(false); }
    if (keyEvent.key === "Escape") { keyEvent.preventDefault(); keyEvent.stopPropagation(); setSummary(before.current); setEditing(false); }
  }

  const isSaved = saved && !saved.undone;
  const label = running ? t("automations.workflows.working", { count }) : stepsText(count);
  const listed = running ? live.map((item) => ({ id: item.call.id, label: item.classified.step.label ?? "", state: item.call.done ? item.call.error ? "failed" as const : "done" as const : "running" as const, judged: !!item.classified.step.judgement }))
    : (draft?.steps.map((item) => ({ id: item.step.id, label: item.step.label, state: "done" as const, judged: !!item.step.judgement }))
      ?? steps.map((item) => ({ id: item.call.id, label: item.classified.step.label ?? "", state: "done" as const, judged: !!item.classified.step.judgement })));

  // One card: closed it is the compact row; open it is the title row, the steps and the footer (no second Save).
  return <div className="my-2 flex flex-col items-end gap-1.5" aria-label={t("automations.workflows.saveAs")}>
    {open ? <section className="w-full max-w-[560px] rounded-surface bg-surface-subtle px-3 py-2.5">
      <div className="flex items-center gap-1">
        <div className="min-w-0 flex-1">
          {editing ? <input ref={editor} aria-label={t("automations.workflows.summary")} value={line} maxLength={LIMITS.summaryLength}
            className="h-7 w-full rounded-control bg-transparent px-1.5 text-[13px] font-semibold outline-2 outline-accent"
            onChange={(change) => setSummary(change.target.value)} onKeyDown={editKeys} onBlur={() => setEditing(false)} />
            : <button type="button" disabled={!!isSaved || running} title={isSaved ? undefined : t("automations.workflows.editSummary")}
              className="block h-7 w-full truncate rounded-control px-1.5 text-start text-[13px] font-semibold enabled:hover:bg-hover disabled:opacity-100"
              onClick={() => { before.current = line; setEditing(true); }}>{line}</button>}
        </div>
        <IconButton size={24} label={t("automations.workflows.hideSteps")} aria-expanded icon={<ChevronDown size={14} className="rotate-180" />} onClick={() => setOpen(false)} />
        <IconButton size={24} label={t("automations.close")} icon={<X size={14} />} onClick={close} />
      </div>
      <p className={`px-1.5 text-xs ${failed ? "text-danger" : "text-muted"}`}>{running ? label : countLine(listed.map((item) => ({ judgement: item.judged })))}</p>
      <ol className="mt-1.5 max-h-56 overflow-auto px-1.5">
        {listed.map((item) => <li key={item.id} className="flex items-center gap-2 py-1 text-[13px]">
          <StateIcon state={item.state} />
          <span className={`min-w-0 flex-1 truncate ${item.state === "running" ? "animate-pulse motion-reduce:animate-none" : ""} ${item.judged ? "text-ink-soft" : ""}`}>{item.label}</span>
          {item.judged && <JudgementTag />}
        </li>)}
      </ol>
      {!running && <div className="mt-1.5 flex items-center gap-2 border-t border-line px-1.5 pt-2">
        {isSaved ? <><Check size={13} className="text-accent" /><span className="text-xs">{t("automations.workflows.savedAs", { name: saved.name })}</span><span className="ms-auto" /><LinkButton onClick={() => void undo()}>{t("automations.undo")}</LinkButton></>
          : <><LinkButton disabled={busy} onClick={() => void getDraft().then(() => setReviewing(true), (error) => setProblem(problemText(error)))}>{t("automations.workflows.reviewSteps")}</LinkButton>
            <span className="ms-auto" /><Button size="sm" variant="primary" disabled={busy} onClick={() => void save()}>{t("common.save")}</Button></>}
      </div>}
      {status && <p role="status" className="px-1.5 pt-2 text-xs text-muted">{status}</p>}
      {problem && <p role="alert" className="px-1.5 pt-2 text-xs text-danger">{problem}</p>}
    </section>
    : <div className="flex items-center gap-1 rounded-surface bg-surface-subtle py-1 ps-2 pe-1">
      <Marks marks={marks} size={18} />
      <button type="button" aria-expanded={false} onClick={() => setOpen(true)} title={t("automations.workflows.showSteps")}
        className={`flex items-center gap-1 rounded-control px-1.5 py-1 text-xs hover:bg-hover ${failed ? "text-danger" : "text-ink-soft"}`}>
        <span aria-live="polite" className={running ? "animate-pulse motion-reduce:animate-none" : ""}>{label}</span>
        <span className="sr-only">{t("automations.workflows.showSteps")}</span>
        <ChevronDown size={12} />
      </button>
      {isSaved ? <span className="flex items-center gap-1 px-1.5 text-xs text-accent"><Check size={12} />{t("automations.workflows.saved")}</span>
        : <button type="button" disabled={running || busy} title={running ? t("automations.workflows.saveWhenDone") : undefined}
          className="rounded-control px-2 py-1 text-xs font-semibold text-ink hover:bg-hover disabled:text-muted-2" onClick={() => void save()}>{t("automations.workflows.saveAs")}</button>}
    </div>}
    {!open && problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    {reviewing && draft && <DraftDialog draft={draft} summary={line} close={() => setReviewing(false)} save={save} />}
  </div>;
}
