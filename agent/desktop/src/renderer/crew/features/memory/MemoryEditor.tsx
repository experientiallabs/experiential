import { useCallback, useEffect, useRef, useState } from "react";
import { ChevronLeft } from "lucide-react";
import type { FileRead } from "../../../../main/crew-features/memory.js";
import { memoryApi, problemOf, useMemoryChanged, type MemoryOwner } from "./api.js";
import { useT } from "../../locales/use-locale.js";

/**
 * One memory file as text: Save writes it only if nobody changed it since it was read. On a
 * conflict the person picks Reload (their draft stays below, so nothing is lost) or Overwrite.
 */
export function MemoryEditor({ owner, path, title, readOnly, placeholder, back, showTitle = true }: {
  owner: MemoryOwner; path: string; title: string; readOnly?: boolean; placeholder: string; back?: () => void; showTitle?: boolean;
}) {
  const t = useT();
  const [file, setFile] = useState<FileRead | null>(null);
  const [draft, setDraft] = useState<string | null>(null);
  const [kept, setKept] = useState<string | null>(null);
  const [conflict, setConflict] = useState<FileRead | null>(null);
  const [saving, setSaving] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  const area = useRef<HTMLTextAreaElement>(null);
  const dirty = draft !== null && draft !== file?.text;
  const dirtyRef = useRef(dirty);
  dirtyRef.current = dirty;
  const baseHash = useRef<string | null>(null);
  baseHash.current = file?.hash ?? null;

  const load = useCallback(() => {
    void memoryApi.read(owner, path).then((next) => {
      // While the person has unsaved edits, a newer version on disk is a conflict to resolve, never a silent base swap.
      if (dirtyRef.current) setConflict((current) => (next.hash === baseHash.current ? null : next.hash === current?.hash ? current : next));
      else { setFile(next); setDraft(null); }
      setProblem(null);
    }, (error) => setProblem(problemOf(error)));
  }, [owner.kind, owner.kind === "person" ? "" : owner.id, path]);
  useMemoryChanged(owner, load);
  useEffect(load, [load]);
  useEffect(() => { if (saved) { const timer = setTimeout(() => setSaved(false), 1200); return () => clearTimeout(timer); } }, [saved]);

  async function save(over?: FileRead) {
    if (!file || draft === null) return;
    setSaving(true); setProblem(null);
    try {
      const result = await memoryApi.save(owner, path, draft, (over ?? file).hash);
      if (result.ok) { setFile({ text: draft, hash: result.hash, exists: true }); setDraft(null); setConflict(null); setSaved(true); }
      else setConflict(result.current);
    } catch (error) { setProblem(problemOf(error)); }
    finally { setSaving(false); }
  }
  function reload() {
    if (!conflict) return;
    setKept(draft); setFile(conflict); setDraft(null); setConflict(null);
  }

  const value = draft ?? file?.text ?? "";
  return <section className="memory-editor" aria-label={title}>
    {showTitle && <div className="memory-editor-head">
      {back && <button type="button" className="memory-back" onClick={back} aria-label={t("knowledge.memory.backToMemory")}><ChevronLeft size={14} />{t("common.back")}</button>}
      <h3 className="memory-editor-title">{title}</h3>
    </div>}
    {conflict && <div role="alert" className="memory-notice">
      <p>{t("knowledge.memory.conflict", { title })}</p>
      <div className="flex gap-2">
        <button type="button" className="button memory-small" onClick={reload}>{t("knowledge.memory.reload")}</button>
        <button type="button" className="button memory-small" onClick={() => void save(conflict)}>{t("knowledge.memory.overwrite")}</button>
      </div>
    </div>}
    <textarea ref={area} className="memory-textarea" aria-label={t("knowledge.memory.textOf", { title })} value={value} readOnly={readOnly} placeholder={placeholder} spellCheck
      disabled={!file} onChange={(event) => { setDraft(event.target.value); setSaved(false); }}
      onKeyDown={(event) => { if ((event.metaKey || event.ctrlKey) && event.key === "s") { event.preventDefault(); void save(); } }} />
    {!readOnly && <div className="memory-editor-actions">
      <button type="button" className="button memory-small memory-primary" disabled={!dirty || saving} onClick={() => void save()}>{saving ? t("knowledge.memory.savingFile") : t("common.save")}</button>
      <button type="button" className="button memory-small" disabled={!dirty || saving} onClick={() => { setDraft(null); setConflict(null); }}>{t("knowledge.memory.discardChanges")}</button>
      <span className="memory-meta ml-auto" role="status">{saved ? t("knowledge.memory.saved") : dirty ? t("knowledge.memory.unsaved") : ""}</span>
    </div>}
    {kept !== null && <div className="memory-kept">
      <div className="flex items-center justify-between gap-2"><p className="memory-meta">{t("knowledge.memory.kept")}</p>
        <button type="button" className="memory-link" onClick={() => setKept(null)}>{t("knowledge.dismiss")}</button></div>
      <pre>{kept}</pre>
    </div>}
    {problem && <p role="alert" className="memory-problem">{problem}</p>}
  </section>;
}
