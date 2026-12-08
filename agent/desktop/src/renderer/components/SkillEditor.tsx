import { useEffect, useRef, useState } from "react";
import { BookOpen, FileInput, Globe2, MessageSquare, Trash2, X } from "lucide-react";
import { skillCategories, skillCategory, type SkillDraft, type SkillSummary } from "../../shared.js";

const empty: SkillDraft = { name: "", description: "", instructions: "" };

export function SkillEditor({ id, existing, close, changed }: {
  id: string | null; existing?: SkillSummary; close: () => void; changed: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [draft, setDraft] = useState<SkillDraft>(empty);
  const [scope, setScope] = useState<"chat" | "app">(existing?.scope === "app" || !id ? "app" : "chat");
  const [loading, setLoading] = useState(!!existing);
  const [busy, setBusy] = useState(false);
  const [remove, setRemove] = useState(false);
  const [error, setError] = useState("");
  const builtin = existing?.scope === "builtin";
  const heading = builtin ? "Built-in skill" : existing ? "Edit skill" : "Add skill";

  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal();
    if (!existing) return;
    let current = true;
    window.desktop.readSkill(id, existing).then((value) => { if (current) { setDraft(value); setLoading(false); } })
      .catch((failure: Error) => { if (current) setError(failure.message); });
    return () => { current = false; };
  }, [id, existing]);

  async function save() {
    setBusy(true); setError("");
    try {
      if (remove && existing) await window.desktop.removeSkill(id, existing);
      else await window.desktop.saveSkill(id, scope, draft, !existing);
      changed();
      dialog.current?.close();
    } catch (failure) { setError((failure as Error).message); }
    finally { setBusy(false); }
  }
  async function importFile() {
    setBusy(true); setError("");
    try {
      const imported = await window.desktop.importSkill();
      if (imported) setDraft(imported);
    } catch (failure) { setError((failure as Error).message); }
    finally { setBusy(false); }
  }

  return <dialog ref={dialog} className="skill-dialog" aria-labelledby="skill-editor-heading" onClose={close} onCancel={(event) => { if (busy) event.preventDefault(); }}>
    <form onSubmit={(event) => { event.preventDefault(); if (!busy && !loading && !builtin) void save(); }}>
      <header className="skill-dialog-header"><BookOpen size={18} /><h2 id="skill-editor-heading">{heading}</h2>
        <button type="button" className="icon-button ml-auto" aria-label="Close skill editor" disabled={busy} onClick={() => dialog.current?.close()}><X size={17} /></button>
      </header>
      <div className="skill-form">
        {error && <p role="alert" className="text-sm text-danger">{error}</p>}
        {remove ? <div><h3 className="font-medium">Delete {existing?.name}?</h3><p className="mt-2 text-sm text-muted">This removes the saved skill from {scope === "chat" ? "this chat" : "all chats on this computer"}. Previous messages stay in your history.</p></div>
          : loading ? !error && <p role="status">Loading skill…</p> : <>
          {!existing && <div className="skill-import"><button type="button" className="button" disabled={busy} onClick={() => void importFile()}><FileInput size={14} />Import SKILL.md</button><span>Copies instructions from a single Markdown file.</span></div>}
          <label>Skill name<input required readOnly={!!existing} disabled={busy} maxLength={64} pattern="[a-z0-9]+(-[a-z0-9]+)*" title="Lowercase letters, numbers, and hyphens" value={draft.name} placeholder="review-changes" onChange={(event) => setDraft({ ...draft, name: event.target.value })} /></label>
          <label>Description<input required readOnly={builtin} disabled={busy} maxLength={1024} value={draft.description} placeholder="When should this skill be used?" onChange={(event) => setDraft({ ...draft, description: event.target.value })} /></label>
          <label>Category<select disabled={builtin || busy} value={draft.category ?? ""} onChange={(event) => setDraft({ ...draft, category: skillCategory(event.target.value) })}>
            <option value="">Uncategorized</option>
            {Object.entries(skillCategories).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select></label>
          {!builtin && <fieldset disabled={!!existing || busy}><legend>Available in</legend><div className="skill-scopes">
            {(["chat", "app"] as const).map((value) => <label key={value}><input type="radio" name="skill-scope" checked={scope === value} disabled={value === "chat" && !id} onChange={() => setScope(value)} />
              <span>{value === "chat" ? <MessageSquare size={14} /> : <Globe2 size={14} />}{value === "chat" ? "This chat" : "All chats"}</span></label>)}
          </div></fieldset>}
          <label>Instructions<textarea required readOnly={builtin} disabled={busy} maxLength={20_000} rows={7} value={draft.instructions} placeholder="Write the steps EXP Code should follow…" onChange={(event) => setDraft({ ...draft, instructions: event.target.value })} /></label>
        </>}
      </div>
      <footer className="skill-dialog-footer">
        {existing && !builtin && !remove && <button className="icon-button mr-auto" type="button" aria-label="Delete skill" disabled={busy || loading} onClick={() => { setError(""); setRemove(true); }}><Trash2 size={16} /></button>}
        <button className="button" type="button" disabled={busy} onClick={() => remove ? setRemove(false) : dialog.current?.close()}>{builtin ? "Done" : "Cancel"}</button>
        {!builtin && <button type="submit" className={remove ? "button skill-delete" : "button primary"} disabled={busy || loading}>{remove ? "Delete skill" : "Save skill"}</button>}
      </footer>
    </form>
  </dialog>;
}
