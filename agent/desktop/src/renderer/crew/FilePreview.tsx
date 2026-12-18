import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type { FilePreview } from "../../shared.js";
import { useT } from "./locales/use-locale.js";

/** A file of the chat's folder, opened in a modal preview. */
export function useFilePreview(conversationId: string | null) {
  const t = useT();
  const [path, setPath] = useState<string | null>(null);
  const [file, setFile] = useState<FilePreview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const request = useRef(0);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { if (path) dialog.current?.showModal(); }, [path]);
  useEffect(() => { setPath(null); request.current += 1; }, [conversationId]);
  function close() { setPath(null); request.current += 1; }
  async function open(next: string) {
    if (!conversationId) return;
    const current = ++request.current;
    setPath(next); setFile(null); setProblem(null);
    try { const read = await window.desktop.preview(conversationId, next); if (current === request.current) setFile(read); }
    catch (error) { if (current === request.current) setProblem((error as Error).message); }
  }
  const view = path && <dialog ref={dialog} aria-label={t("crew.preview.label", { path })} className="preview-modal" onClose={close}>
    <header className="flex items-center gap-3 border-b border-line p-4"><span className="min-w-0 flex-1 truncate text-sm font-medium">{path}</span>
      <button className="button" onClick={() => { if (conversationId) void window.desktop.reveal(conversationId, path).catch((error: Error) => setProblem(error.message)); }}>{t("crew.preview.showInFolder")}</button>
      <button aria-label={t("crew.preview.close")} className="icon-button" onClick={close}><X size={18} /></button></header>
    <div className="min-h-0 flex-1 overflow-auto p-5">{problem ? <p role="alert" className="text-sm text-muted">{problem}</p>
      : file?.image ? <img className="mx-auto max-h-full max-w-full" src={file.image} alt={file.path} />
      : file?.text !== undefined ? <pre className="whitespace-pre-wrap break-words text-xs leading-6">{file.text}</pre>
      : <p className="text-sm text-muted">{t("crew.preview.loading")}</p>}</div>
  </dialog>;
  return { open: (next: string) => void open(next), dialog: view };
}
