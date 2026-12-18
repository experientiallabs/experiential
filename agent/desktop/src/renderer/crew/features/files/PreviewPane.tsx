import { useEffect, useRef, useState } from "react";
import { Download, ExternalLink, FolderOpen, MessageSquarePlus, X } from "lucide-react";
import type { CrewChat } from "../../../../shared.js";
import type { FilesApi, FilesEntry, FilesPreview, FilesRootKey } from "../../../../main/crew-features/files-types.js";
import { crewFeature } from "../../view.js";
import { Comments, type CommentTarget } from "./Comments.js";
import { baseName, changedLine, formatSize } from "./format.js";
import { Viewer, ViewerBoundary } from "./viewers.js";

const api = crewFeature<FilesApi>("files");

/** The line a selection inside the line-numbered viewer starts on. */
function selectedLine(container: HTMLElement | null): number | null {
  const node = window.getSelection()?.anchorNode;
  if (!node || !container?.contains(node)) return null;
  const row = (node instanceof Element ? node : node.parentElement)?.closest("tr[data-line]");
  return row ? Number(row.getAttribute("data-line")) : null;
}

/** A file beside the list: its viewer, actions and comments. */
export function PreviewPane({ root, path, entry, target, chatKey, close, report }: {
  root: FilesRootKey; path: string; entry: FilesEntry | undefined; target: CommentTarget | null;
  chatKey: (chat: CrewChat) => string; close: () => void; report: (problem: string) => void;
}) {
  const [preview, setPreview] = useState<FilesPreview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [wrap, setWrap] = useState(false);
  const [formatted, setFormatted] = useState(true);
  const [composer, setComposer] = useState<{ line: number | null } | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const body = useRef<HTMLDivElement>(null);
  const shortcut = /Mac/.test(navigator.platform) ? "⌘⇧C" : "Ctrl+Shift+C";
  const stamp = entry ? `${entry.modified}:${entry.size}` : "";
  useEffect(() => {
    let current = true;
    setProblem(null);
    void api.preview(root, path).then((read) => { if (current) setPreview(read); }, (error: Error) => { if (current) { setPreview(null); setProblem(error.message); } });
    return () => { current = false; };
  }, [root, path, stamp]);
  useEffect(() => { setComposer(null); setPreview(null); }, [root, path]);

  const act = (action: () => Promise<unknown>) => void action().catch((error: Error) => report(error.message));
  const comment = (line: number | null) => setComposer({ line });
  const textual = preview && (preview.kind === "code" || preview.kind === "text" || preview.kind === "html" || (preview.kind === "markdown" && !formatted));
  return <section className="files-preview" aria-label={`Preview of ${baseName(path)}`}
    onKeyDown={(event) => {
      if (event.key.toLowerCase() === "c" && event.shiftKey && (event.metaKey || event.ctrlKey)) { event.preventDefault(); comment(selectedLine(body.current)); }
    }}>
    <header className="files-preview-head">
      <div className="min-w-0 flex-1">
        <h3 title={path}>{baseName(path)}</h3>
        <p className="files-meta truncate">{[path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : null, entry ? changedLine(entry) : null, preview ? formatSize(preview.size) : null].filter(Boolean).join(" · ")}</p>
      </div>
      <button type="button" className="icon-button" aria-label="Comment" title={`Comment (${shortcut})`} onClick={() => comment(null)}><MessageSquarePlus size={16} /></button>
      <button type="button" className="icon-button" aria-label="Show in folder" title="Show in folder" onClick={() => act(() => api.reveal(root, path))}><FolderOpen size={16} /></button>
      <button type="button" className="icon-button" aria-label="Open" title="Open in its app" onClick={() => act(() => api.open(root, path))}><ExternalLink size={16} /></button>
      <button type="button" className="icon-button" aria-label="Save a copy" title="Save a copy" onClick={() => act(async () => {
        const saved = await api.download(root, path);
        if (saved) setSaved(`Saved to ${saved}`);
      })}><Download size={16} /></button>
      <button type="button" className="icon-button" aria-label="Close preview" title="Close preview" onClick={close}><X size={16} /></button>
    </header>
    {saved && <p role="status" className="files-status">{saved}</p>}
    {(preview?.kind === "markdown" || textual) && <div className="files-view-toggles">
      {preview?.kind === "markdown" && <button type="button" aria-pressed={formatted} onClick={() => setFormatted(!formatted)}>{formatted ? "View source" : "View formatted"}</button>}
      {textual && preview.kind !== "text" && <button type="button" aria-pressed={wrap} onClick={() => setWrap(!wrap)}>{wrap ? "No wrap" : "Wrap lines"}</button>}
      {textual && <span className="files-meta">Click a line number to comment on it</span>}
    </div>}
    <div ref={body} className="files-preview-body">
      {problem ? <p role="alert" className="files-note">{problem}</p>
        : !preview ? <p className="files-note">Loading preview...</p>
        : <ViewerBoundary resetKey={`${root}/${path}`}><Viewer preview={preview} wrap={wrap} formatted={formatted} commentLine={(line) => comment(line)} /></ViewerBoundary>}
      {preview?.kind === "none" && <div className="files-actions files-actions-start">
        <button type="button" className="button" onClick={() => act(() => api.open(root, path))}>Open</button>
        <button type="button" className="button" onClick={() => act(() => api.reveal(root, path))}>Show in folder</button>
      </div>}
    </div>
    <Comments root={root} path={path} composing={composer !== null} line={composer?.line ?? null} closeComposer={() => setComposer(null)}
      target={target} chatKey={chatKey} report={report} />
  </section>;
}
