import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { Download, FolderOpen, X } from "lucide-react";
import type { FilePreview } from "../../../../shared.js";
import { cardsApi } from "./pending.js";
import { isTablePath, parseTable } from "./table.js";

const WIDTH_KEY = "crew-file-pane-width";
const MIN = 280;
const MAX = 960;
const ROWS_SHOWN = 1000;
const clamp = (value: number) => Math.min(MAX, Math.max(MIN, Math.round(value)));
function storedWidth(): number {
  try { const value = Number(localStorage.getItem(WIDTH_KEY)); return value ? clamp(value) : 440; } catch { return 440; }
}

function Table({ text, path }: { text: string; path: string }) {
  const table = parseTable(text, /\.tsv$/i.test(path) ? "\t" : ",");
  if ("tooLarge" in table) return <p className="text-sm text-muted">{table.tooLarge} Use Show in folder to open it in another app.</p>;
  const [head, ...body] = table.rows;
  const shown = body.slice(0, ROWS_SHOWN);
  return <>
    <table className="crew-file-table">
      {head && <thead><tr>{Array.from({ length: table.columns }, (_, index) => <th key={index} scope="col">{head[index] ?? ""}</th>)}</tr></thead>}
      <tbody>{shown.map((row, rowIndex) => <tr key={rowIndex}>{Array.from({ length: table.columns }, (_, index) => <td key={index}>{row[index] ?? ""}</td>)}</tr>)}</tbody>
    </table>
    {body.length > shown.length && <p className="crew-card-meta mt-2">Showing the first {ROWS_SHOWN.toLocaleString()} of {body.length.toLocaleString()} rows.</p>}
  </>;
}

type SaveState = { kind: "idle" } | { kind: "saving" } | { kind: "saved"; path: string } | { kind: "failed"; message: string };

/** One file of the chat's folder, in a resizable panel beside the chat. */
export function FilePane({ conversationId, path, onClose }: { conversationId: string; path: string; onClose(): void }) {
  const [file, setFile] = useState<FilePreview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [width, setWidth] = useState(storedWidth);
  const [save, setSave] = useState<SaveState>({ kind: "idle" });
  const drag = useRef<{ x: number; width: number } | null>(null);
  const name = path.slice(path.lastIndexOf("/") + 1);
  useEffect(() => {
    let current = true;
    setFile(null); setProblem(null); setSave({ kind: "idle" });
    window.desktop.preview(conversationId, path).then((read) => { if (current) setFile(read); }, (error: Error) => { if (current) setProblem(error.message); });
    return () => { current = false; };
  }, [conversationId, path]);
  function resize(next: number) {
    const value = clamp(next);
    setWidth(value);
    try { localStorage.setItem(WIDTH_KEY, String(value)); } catch { /* the width is only remembered when storage works */ }
  }
  async function saveCopy() {
    setSave({ kind: "saving" });
    try {
      const saved = await cardsApi.saveFileCopy(conversationId, path);
      setSave(saved ? { kind: "saved", path: saved } : { kind: "idle" });
    } catch (error) { setSave({ kind: "failed", message: (error as Error).message }); }
  }
  return <aside className="crew-file-pane" style={{ width }} aria-label={`${name} beside the chat`}
    onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); onClose(); } }}>
    <div className="crew-file-pane-handle" role="separator" aria-orientation="vertical" aria-label="Resize the file panel" tabIndex={0}
      aria-valuemin={MIN} aria-valuemax={MAX} aria-valuenow={width}
      onKeyDown={(event: KeyboardEvent) => {
        if (event.key === "ArrowLeft") { event.preventDefault(); resize(width + 24); }
        if (event.key === "ArrowRight") { event.preventDefault(); resize(width - 24); }
      }}
      onPointerDown={(event: PointerEvent<HTMLDivElement>) => { event.currentTarget.setPointerCapture(event.pointerId); drag.current = { x: event.clientX, width }; }}
      onPointerMove={(event) => { if (drag.current) resize(drag.current.width + drag.current.x - event.clientX); }}
      onPointerUp={() => { drag.current = null; }} />
    <header className="crew-file-pane-head">
      <span className="min-w-0 flex-1 truncate text-[13px] font-medium" title={path}>{name}</span>
      <button type="button" className="icon-button" aria-label="Save a copy" title="Save a copy" disabled={save.kind === "saving"} onClick={() => void saveCopy()}><Download size={15} /></button>
      <button type="button" className="icon-button" aria-label="Show in folder" title="Show in folder"
        onClick={() => window.desktop.reveal(conversationId, path).catch((error: Error) => setProblem(error.message))}><FolderOpen size={15} /></button>
      <button type="button" className="icon-button" aria-label="Close" title="Close" onClick={onClose}><X size={15} /></button>
    </header>
    {save.kind !== "idle" && <p className="crew-file-pane-status" role="status">
      {save.kind === "saving" ? "Saving..." : save.kind === "saved" ? `Saved to ${save.path}` : <>Couldn't save: {save.message} <button type="button" className="crew-card-link" onClick={() => void saveCopy()}>Try again</button></>}
    </p>}
    <div className="crew-file-pane-body">
      {problem ? <p role="alert" className="text-sm text-muted">{problem}</p>
        : !file ? <p className="text-sm text-muted">Loading preview...</p>
        : file.image ? <img className="mx-auto max-w-full" src={file.image} alt={name} />
        : file.text !== undefined && isTablePath(path) ? <Table text={file.text} path={path} />
        : <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-6">{file.text}</pre>}
      {file?.truncated && <p className="crew-card-meta mt-2">Only the start of this file is shown.</p>}
    </div>
  </aside>;
}
