import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { TriangleAlert, X } from "lucide-react";
import { useBackdropClose } from "../../../components/dialog-backdrop.js";
import { problemText } from "./api.js";

/**
 * The skills feature's dialogs: one modal frame (Escape cancels unless busy, Tab stays inside, a
 * click on the scrim cancels when idle), the review-before-enabling dialog, a small prompt, the
 * new-skill form and a confirm that focuses Cancel.
 */
function SkillsDialog({ title, close, busy = false, wide = false, children, footer, onSubmit, label }: {
  title: string; close: () => void; busy?: boolean; wide?: boolean; children: ReactNode; footer: ReactNode; onSubmit?: () => void; label?: string;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const backdrop = useBackdropClose(() => { if (!busy) dialog.current?.close(); });
  useEffect(() => {
    dialog.current?.showModal();
    dialog.current?.querySelector<HTMLElement>("[data-autofocus]")?.focus();
  }, []);
  return <dialog ref={dialog} className={`skills-dialog${wide ? " wide" : ""}`} aria-label={label ?? title} onClose={close} {...backdrop}
    onCancel={(event) => { if (busy) event.preventDefault(); }}>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); if (!busy) onSubmit?.(); }}>
      <header><h2>{title}</h2><button type="button" className="icon-button ml-auto" aria-label="Close" disabled={busy} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
      <div className="skills-dialog-body">{children}</div>
      <footer>{footer}</footer>
    </form>
  </dialog>;
}

export function Warnings({ warnings }: { warnings: readonly string[] }) {
  if (!warnings.length) return null;
  return <p className="skills-warnings" role="note"><TriangleAlert size={14} aria-hidden="true" /><span>{warnings.join(". ")}.</span></p>;
}

/** Shows the full SKILL.md before a skill is switched on. Cancel has focus: enabling is a deliberate click. */
export function ReviewDialog({ name, source, warnings, text, enable, discard, close }: {
  name: string; source?: string; warnings: readonly string[]; text: string;
  /** Without `enable` the dialog only shows the skill. */
  enable?: () => Promise<void>; discard?: () => Promise<void>; close: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  async function act(action: () => Promise<void>) {
    setBusy(true); setProblem("");
    try { await action(); close(); } catch (error) { setProblem(problemText(error)); setBusy(false); }
  }
  return <SkillsDialog title={enable ? `Review ${name} before enabling` : name} close={close} busy={busy} wide footer={enable ? <>
    {discard && <button type="button" className="button mr-auto" data-danger="" disabled={busy} onClick={() => void act(discard)}>Discard</button>}
    <button type="button" className="button" data-autofocus disabled={busy} onClick={close}>Cancel</button>
    <button type="button" className="button primary" disabled={busy} onClick={() => void act(enable)}>Enable reviewed skill</button>
  </> : <button type="button" className="button" data-autofocus onClick={close}>Close</button>}>
    {source && <p className="text-xs text-muted">Source: {source}</p>}
    <Warnings warnings={warnings} />
    <pre className="skills-pre" tabIndex={0} aria-label="SKILL.md">{text}</pre>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </SkillsDialog>;
}

/** One field and an action: a name, a path, or pasted SKILL.md text. */
export function PromptDialog({ title, label, placeholder, initial = "", action, multiline = false, run, close }: {
  title: string; label: string; placeholder?: string; initial?: string; action: string; multiline?: boolean;
  run: (value: string) => Promise<void>; close: () => void;
}) {
  const [value, setValue] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  async function submit() {
    if (!value.trim()) return;
    setBusy(true); setProblem("");
    try { await run(value); close(); } catch (error) { setProblem(problemText(error)); setBusy(false); }
  }
  return <SkillsDialog title={title} close={close} busy={busy} onSubmit={() => void submit()} wide={multiline} footer={<>
    <button type="button" className="button" disabled={busy} onClick={close}>Cancel</button>
    <button type="submit" className="button primary" disabled={busy || !value.trim()}>{busy ? `${action.replace(/e$/, "")}ing...` : action}</button>
  </>}>
    <label className="skills-field"><span>{label}</span>
      {multiline ? <textarea data-autofocus rows={12} className="font-mono" value={value} placeholder={placeholder} onChange={(event) => setValue(event.target.value)}
        onKeyDown={(event) => { if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); void submit(); } }} />
        : <input data-autofocus className="font-mono" value={value} placeholder={placeholder} onChange={(event) => setValue(event.target.value)} />}
    </label>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </SkillsDialog>;
}

/** A skill written by hand: name, one line on what it does, and its instructions. On at once: the person wrote it. */
export function NewSkillDialog({ where, create, close }: { where: string; create: (draft: { name: string; description: string; instructions: string }) => Promise<void>; close: () => void }) {
  const [draft, setDraft] = useState({ name: "", description: "", instructions: "" });
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const set = (field: keyof typeof draft) => (event: { target: { value: string } }) => setDraft({ ...draft, [field]: event.target.value });
  async function submit() {
    setBusy(true); setProblem("");
    try { await create(draft); close(); } catch (error) { setProblem(problemText(error)); setBusy(false); }
  }
  return <SkillsDialog title={`New skill for ${where}`} close={close} busy={busy} wide onSubmit={() => void submit()} footer={<>
    <button type="button" className="button" disabled={busy} onClick={close}>Cancel</button>
    <button type="submit" className="button primary" disabled={busy || !draft.name.trim() || !draft.description.trim() || !draft.instructions.trim()}>Create skill</button>
  </>}>
    <label className="skills-field"><span>Name</span><input data-autofocus maxLength={64} placeholder="weekly-report" value={draft.name} onChange={set("name")} /></label>
    <label className="skills-field"><span>What it does, in one line</span><input maxLength={1024} value={draft.description} onChange={set("description")} /></label>
    <label className="skills-field"><span>Instructions</span><textarea rows={9} maxLength={20_000} value={draft.instructions} onChange={set("instructions")} /></label>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </SkillsDialog>;
}

export function ConfirmDialog({ title, detail, action, run, close }: { title: string; detail: string; action: string; run: () => Promise<void>; close: () => void }) {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  return <SkillsDialog title={title} close={close} busy={busy} footer={<>
    <button type="button" className="button" data-autofocus disabled={busy} onClick={close}>Cancel</button>
    <button type="button" className="button danger" disabled={busy} onClick={() => {
      setBusy(true);
      void run().then(close, (error) => { setProblem(problemText(error)); setBusy(false); });
    }}>{action}</button>
  </>}>
    <p className="text-[13px] leading-5 text-muted">{detail}</p>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </SkillsDialog>;
}
