/**
 * The save offer of a finished turn. Nothing shows while the bot works or until the person picks
 * "Save as workflow" in the message's menu (`captureOffered` decides when that entry shows); the
 * entry opens one card under the turn (title, steps, "Review steps · Save"), the summary editable in
 * place and a full review in a dialog.
 */
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Check, X } from "lucide-react";
import type { RunEvent, Turn } from "../../../shared.js";
import { actionCount, classify, runSteps, toolCalls, WORTH_SAVING } from "../../../main/crew/workflows/classify.js";
import { localSummary } from "../../../main/crew/workflows/draft.js";
import { EDIT_TOOL, LIMITS, RUN_TOOL, type WorkflowDraft, type WorkflowInput } from "../../../main/crew/workflows/types.js";
import type { CrewView } from "../slots/types.js";
import { countLine, DraftDialog } from "./DraftDialog.js";
import { api, countClose, offerResting, problemText, rememberSave, resetCloses, savedRun, useWorkflows, type SavedRun } from "./store.js";
import { useT } from "../locales/use-locale.js";
import { JudgementTag, StateIcon } from "./ui.js";
import { CardLink } from "../chat/cards/CardLink.js";
import { Button, IconButton } from "../../ui/index.js";

const closed = new Set<string>();
/** Cards a menu pick asked to open, by `conversation:run`, and the mounted cards listening for one. */
const requested = new Set<string>();
const listeners = new Set<(key: string) => void>();

/** Opens the save card of one finished turn (the message menu's "Save as workflow"). */
export function openCapture(conversationId: string, runId: string): void {
  const key = `${conversationId}:${runId}`;
  requested.add(key);
  for (const listen of listeners) listen(key);
}

/** Whether a finished turn offers "Save as workflow": the same test the card makes before it shows. */
export function captureOffered(turn: Turn, running: boolean, offer: boolean): boolean {
  // B9: three closes in a row rest the offer for a day.
  if (running || !offer || offerResting()) return false;
  const calls = toolCalls(turn.events);
  if (calls.some((call) => call.name === RUN_TOOL || call.name === EDIT_TOOL)) return false;
  const end = turn.events.findLast((item) => item.type === "run_end");
  return end?.type === "run_end" && end.status === "complete" && actionCount(runSteps(calls)) >= WORTH_SAVING;
}

export function CaptureCard({ event, turn, running, view }: { event: Extract<RunEvent, { type: "run_start" }>; turn: Turn; running: boolean; view: CrewView }) {
  const t = useT();
  const { offer } = useWorkflows();
  const key = `${view.conversationId ?? ""}:${event.runId}`;
  const [open, setOpen] = useState(() => requested.has(key));
  const [hidden, setHidden] = useState(() => closed.has(key));
  useEffect(() => {
    const listen = (wanted: string) => { if (wanted === key) { closed.delete(key); setHidden(false); setOpen(true); } };
    listeners.add(listen);
    return () => { listeners.delete(listen); };
  }, [key]);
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

  // Only a picked offer shows: never a pill while the bot works or under every finished turn.
  if (!open || !offer || hidden || usesWorkflow || running || !(complete && worth)) return null;

  const failed = live.some((item) => item.call.done && item.call.error);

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
      // GP-21: a summary the person did not edit is replaced by the helper model's one line.
      if (summary === null && !choices) void api.polishSummary(result.name).then((polished) => { if (polished) setSummary(polished); }, () => undefined);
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
    requested.delete(key);
    countClose();
    setHidden(true);
  }
  function editKeys(keyEvent: KeyboardEvent<HTMLInputElement>) {
    if (keyEvent.nativeEvent.isComposing) return;
    if (keyEvent.key === "Enter") { keyEvent.preventDefault(); setEditing(false); }
    if (keyEvent.key === "Escape") { keyEvent.preventDefault(); keyEvent.stopPropagation(); setSummary(before.current); setEditing(false); }
  }

  const isSaved = saved && !saved.undone;
  const listed = (draft?.steps.map((item) => ({ id: item.step.id, label: item.step.label, state: "done" as const, judged: !!item.step.judgement }))
      ?? steps.map((item) => ({ id: item.call.id, label: item.classified.step.label ?? "", state: "done" as const, judged: !!item.classified.step.judgement })));

  // One card: the title row, the steps and the footer.
  return <div className="my-2 flex flex-col items-end gap-1.5" aria-label={t("automations.workflows.saveAs")}>
    <section className="w-full max-w-[560px] rounded-surface bg-surface-subtle px-3 py-2.5">
      <div className="flex items-center gap-1">
        <div className="min-w-0 flex-1">
          {editing ? <input ref={editor} aria-label={t("automations.workflows.summary")} value={line} maxLength={LIMITS.summaryLength}
            className="h-7 w-full rounded-control bg-transparent px-1.5 text-[13px] font-semibold outline-2 outline-accent"
            onChange={(change) => setSummary(change.target.value)} onKeyDown={editKeys} onBlur={() => setEditing(false)} />
            : <button type="button" disabled={!!isSaved || running} title={isSaved ? undefined : t("automations.workflows.editSummary")}
              className="block h-7 w-full truncate rounded-control px-1.5 text-start text-[13px] font-semibold enabled:hover:bg-hover disabled:opacity-100"
              onClick={() => { before.current = line; setEditing(true); }}>{line}</button>}
        </div>
        <IconButton size={24} label={t("automations.close")} icon={<X size={14} />} onClick={close} />
      </div>
      <p className={`px-1.5 text-xs ${failed ? "text-danger" : "text-muted"}`}>{countLine(listed.map((item) => ({ judgement: item.judged })))}</p>
      <ol className="mt-1.5 max-h-56 overflow-auto px-1.5">
        {listed.map((item) => <li key={item.id} className="flex items-center gap-2 py-1 text-[13px]">
          <StateIcon state={item.state} />
          <span className={`min-w-0 flex-1 truncate ${item.judged ? "text-ink-soft" : ""}`}>{item.label}</span>
          {item.judged && <JudgementTag />}
        </li>)}
      </ol>
      {!running && <div className="mt-1.5 flex items-center gap-2 border-t border-line px-1.5 pt-2">
        {isSaved ? <><Check size={13} className="text-accent" /><span className="text-xs">{t("automations.workflows.savedAs", { name: saved.name })}</span><span className="ms-auto" /><CardLink onClick={() => void undo()}>{t("automations.undo")}</CardLink></>
          : <><CardLink disabled={busy} onClick={() => void getDraft().then(() => setReviewing(true), (error) => setProblem(problemText(error)))}>{t("automations.workflows.reviewSteps")}</CardLink>
            <span className="ms-auto" /><Button size="sm" variant="primary" disabled={busy} onClick={() => void save()}>{t("common.save")}</Button></>}
      </div>}
      {status && <p role="status" className="px-1.5 pt-2 text-xs text-muted">{status}</p>}
      {problem && <p role="alert" className="px-1.5 pt-2 text-xs text-danger">{problem}</p>}
    </section>
    {reviewing && draft && <DraftDialog draft={draft} summary={line} close={() => setReviewing(false)} save={save} />}
  </div>;
}
