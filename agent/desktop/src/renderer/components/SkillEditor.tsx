import { useEffect, useRef, useState } from "react";
import { BookOpen, FileInput, Globe2, MessageSquare, Trash2, X } from "lucide-react";
import { skillCategories, skillCategory, type SkillDraft, type SkillSummary } from "../../shared.js";
import { useT } from "../crew/locales/use-locale.js";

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
  const t = useT();
  const builtin = existing?.scope === "builtin";
  const heading = t(builtin ? "classic.settings.skills.builtin" : existing ? "classic.settings.skills.edit" : "classic.settings.skills.add");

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
        <button type="button" className="icon-button ms-auto" aria-label={t("classic.settings.skills.close")} disabled={busy} onClick={() => dialog.current?.close()}><X size={17} /></button>
      </header>
      <div className="skill-form">
        {error && <p role="alert" className="text-sm text-danger">{error}</p>}
        {remove ? <div><h3 className="font-medium">{t("classic.settings.skills.deleteNamed", { name: existing?.name ?? "" })}</h3><p className="mt-2 text-sm text-muted">{t(scope === "chat" ? "classic.settings.skills.deleteFromChat" : "classic.settings.skills.deleteFromApp")}</p></div>
          : loading ? !error && <p role="status">{t("classic.settings.skills.loading")}</p> : <>
          {!existing && <div className="skill-import"><button type="button" className="button" disabled={busy} onClick={() => void importFile()}><FileInput size={14} />{t("classic.settings.skills.import")}</button><span>{t("classic.settings.skills.importHint")}</span></div>}
          <label>{t("classic.settings.skills.name")}<input required readOnly={!!existing} disabled={busy} maxLength={64} pattern="[a-z0-9]+(-[a-z0-9]+)*" title={t("classic.settings.skills.nameRule")} value={draft.name} placeholder="review-changes" onChange={(event) => setDraft({ ...draft, name: event.target.value })} /></label>
          <label>{t("classic.settings.skills.description")}<input required readOnly={builtin} disabled={busy} maxLength={1024} value={draft.description} placeholder={t("classic.settings.skills.descriptionPlaceholder")} onChange={(event) => setDraft({ ...draft, description: event.target.value })} /></label>
          <label>{t("classic.settings.skills.category")}<select disabled={builtin || busy} value={draft.category ?? ""} onChange={(event) => setDraft({ ...draft, category: skillCategory(event.target.value) })}>
            <option value="">{t("classic.settings.skills.uncategorized")}</option>
            {Object.keys(skillCategories).map((value) => <option key={value} value={value}>{t(`classic.skills.category.${value}`)}</option>)}
          </select></label>
          {!builtin && <fieldset disabled={!!existing || busy}><legend>{t("classic.settings.skills.availableIn")}</legend><div className="skill-scopes">
            {(["chat", "app"] as const).map((value) => <label key={value}><input type="radio" name="skill-scope" checked={scope === value} disabled={value === "chat" && !id} onChange={() => setScope(value)} />
              <span>{value === "chat" ? <MessageSquare size={14} /> : <Globe2 size={14} />}{t(value === "chat" ? "classic.settings.skills.thisChat" : "classic.settings.skills.allChats")}</span></label>)}
          </div></fieldset>}
          <label>{t("classic.settings.skills.instructions")}<textarea required readOnly={builtin} disabled={busy} maxLength={20_000} rows={7} value={draft.instructions} placeholder={t("classic.settings.skills.instructionsPlaceholder")} onChange={(event) => setDraft({ ...draft, instructions: event.target.value })} /></label>
        </>}
      </div>
      <footer className="skill-dialog-footer">
        {existing && !builtin && !remove && <button className="icon-button me-auto" type="button" aria-label={t("classic.settings.skills.delete")} disabled={busy || loading} onClick={() => { setError(""); setRemove(true); }}><Trash2 size={16} /></button>}
        <button className="button" type="button" disabled={busy} onClick={() => remove ? setRemove(false) : dialog.current?.close()}>{t(builtin ? "classic.settings.skills.done" : "classic.settings.common.cancel")}</button>
        {!builtin && <button type="submit" className={remove ? "button skill-delete" : "button primary"} disabled={busy || loading}>{t(remove ? "classic.settings.skills.delete" : "classic.settings.skills.save")}</button>}
      </footer>
    </form>
  </dialog>;
}
