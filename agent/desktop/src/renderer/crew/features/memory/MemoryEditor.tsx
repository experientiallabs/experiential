import { useCallback, useEffect, useRef, useState } from "react";
import { ChevronLeft, CircleAlert, Copy } from "lucide-react";
import type { FileRead } from "../../../../main/crew-features/memory.js";
import { memoryApi, problemOf, useMemoryChanged, type MemoryOwner } from "./api.js";
import { useT } from "../../locales/use-locale.js";
import { Button } from "../../../ui/index.js";

/**
 * One memory file as text: Save writes it only if nobody changed it since it was read. On a
 * conflict the person picks Reload (their draft stays below, so nothing is lost) or Overwrite.
 * With `autosave` it saves itself 700 ms after typing stops and when the field loses focus; a
 * conflict then loads the newer version and keeps the person's text below it.
 */
export function MemoryEditor({ owner, path, title, readOnly, placeholder, back, showTitle = true, autosave = false, rows }: {
  owner: MemoryOwner; path: string; title: string; readOnly?: boolean; placeholder: string; back?: () => void; showTitle?: boolean; autosave?: boolean; rows?: number;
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
  /** The version this editor last wrote: its own `changed` event is never read as someone else's change. */
  const written = useRef<string | null>(null);

  const load = useCallback(() => {
    void memoryApi.read(owner, path).then((next) => {
      // While the person has unsaved edits, a newer version on disk is a conflict to resolve, never a silent base swap.
      if (next.hash === written.current) { if (!dirtyRef.current) { setFile(next); setDraft(null); } }
      else if (dirtyRef.current) setConflict((current) => (next.hash === baseHash.current ? null : next.hash === current?.hash ? current : next));
      else { setFile(next); setDraft(null); }
      setProblem(null);
    }, (error) => setProblem(problemOf(error)));
  }, [owner.kind, owner.kind === "person" ? "" : owner.id, path]);
  useMemoryChanged(owner, load);
  useEffect(load, [load]);
  useEffect(() => { if (saved && !autosave) { const timer = setTimeout(() => setSaved(false), 1200); return () => clearTimeout(timer); } }, [saved, autosave]);

  async function save(over?: FileRead) {
    if (!file || draft === null) return;
    setSaving(true); setProblem(null);
    try {
      // The text the version was read from: a daily log adds lines appended since then instead of a conflict.
      const result = await memoryApi.save(owner, path, draft, (over ?? file).hash, (over ?? file).text);
      if (result.ok) {
        // Settled before the next render, so a `changed` event for this write that lands first reads as current.
        written.current = result.hash; dirtyRef.current = false; baseHash.current = result.hash;
        setFile({ text: result.text ?? draft, hash: result.hash, exists: true }); setDraft(null); setConflict(null); setSaved(true); }
      else if (autosave) { setKept(draft); setFile(result.current); setDraft(null); setConflict(null); }
      else setConflict(result.current);
    } catch (error) { setProblem(problemOf(error)); }
    finally { setSaving(false); }
  }
  // Autosave: 700 ms after the last keystroke (and on blur, below).
  const saveRef = useRef(save);
  saveRef.current = save;
  useEffect(() => {
    if (!autosave || !dirty || saving) return;
    const timer = setTimeout(() => void saveRef.current(), 700);
    return () => clearTimeout(timer);
  }, [autosave, draft, saving]);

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
      <p><CircleAlert size={16} aria-hidden="true" />{t("knowledge.memory.conflict", { title })}</p>
      <div className="flex gap-2">
        <Button size="sm" onClick={reload}>{t("knowledge.memory.reload")}</Button>
        <Button size="sm" onClick={() => void save(conflict)}>{t("knowledge.memory.overwrite")}</Button>
      </div>
    </div>}
    <textarea ref={area} className="memory-textarea" aria-label={t("knowledge.memory.textOf", { title })} value={value} readOnly={readOnly} placeholder={placeholder} spellCheck
      disabled={!file} rows={rows} onChange={(event) => { setDraft(event.target.value); setSaved(false); }}
      onBlur={() => { if (autosave && dirty && !saving) void save(); }}
      onKeyDown={(event) => { if ((event.metaKey || event.ctrlKey) && event.key === "s") { event.preventDefault(); void save(); } }} />
    {autosave && !readOnly && <p className="memory-meta memory-autosave" role="status">{saving ? t("knowledge.memory.savingFile") : saved ? t("knowledge.memory.saved") : dirty ? t("knowledge.memory.unsaved") : ""}</p>}
    {!autosave && !readOnly && (dirty || saving || saved) && <div className="memory-editor-actions">
      {(dirty || saving) && <>
        <Button size="sm" variant="primary" disabled={!dirty || saving} onClick={() => void save()}>{saving ? t("knowledge.memory.savingFile") : t("common.save")}</Button>
        <Button size="sm" disabled={saving} onClick={() => { setDraft(null); setConflict(null); }}>{t("knowledge.memory.discardChanges")}</Button>
      </>}
      <span className="memory-meta ms-auto" role="status">{saved ? t("knowledge.memory.saved") : dirty ? t("knowledge.memory.unsaved") : ""}</span>
    </div>}
    {kept !== null && <div className="memory-kept">
      <div className="flex items-center gap-2"><p className="memory-meta me-auto">{t("knowledge.memory.kept")}</p>
        <button type="button" className="memory-link" onClick={() => void window.desktop.copyText(kept)}><Copy size={12} aria-hidden="true" />{t("knowledge.memory.copyDraft")}</button>
        <button type="button" className="memory-link" onClick={() => setKept(null)}>{t("knowledge.dismiss")}</button></div>
      <pre>{kept}</pre>
    </div>}
    {problem && <p role="alert" className="memory-problem">{problem}</p>}
  </section>;
}
