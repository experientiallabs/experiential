import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { Download, FolderOpen, X } from "lucide-react";
import type { FilePreview } from "../../../../shared.js";
import { cardsApi } from "./pending.js";
import { isTablePath, parseTable } from "./table.js";
import { useT } from "../../locales/use-locale.js";

const WIDTH_KEY = "crew-file-pane-width";
const MIN = 280;
const MAX = 960;
const ROWS_SHOWN = 1000;
const clamp = (value: number) => Math.min(MAX, Math.max(MIN, Math.round(value)));
function storedWidth(): number {
  try { const value = Number(localStorage.getItem(WIDTH_KEY)); return value ? clamp(value) : 440; } catch { return 440; }
}

function Table({ text, path }: { text: string; path: string }) {
  const t = useT();
  const table = parseTable(text, /\.tsv$/i.test(path) ? "\t" : ",");
  if ("tooLarge" in table) return <p className="text-sm text-muted">{t("chatui.table.tooLarge", { reason: table.tooLarge })}</p>;
  const [head, ...body] = table.rows;
  const shown = body.slice(0, ROWS_SHOWN);
  return <>
    <table className="crew-file-table">
      {head && <thead><tr>{Array.from({ length: table.columns }, (_, index) => <th key={index} scope="col">{head[index] ?? ""}</th>)}</tr></thead>}
      <tbody>{shown.map((row, rowIndex) => <tr key={rowIndex}>{Array.from({ length: table.columns }, (_, index) => <td key={index}>{row[index] ?? ""}</td>)}</tr>)}</tbody>
    </table>
    {body.length > shown.length && <p className="crew-card-meta mt-2">{t("chatui.table.showing", { shown: ROWS_SHOWN, total: body.length })}</p>}
  </>;
}

type SaveState = { kind: "idle" } | { kind: "saving" } | { kind: "saved"; path: string } | { kind: "failed"; message: string };

/** One file of the chat's folder, in a resizable panel beside the chat. */
export function FilePane({ conversationId, path, onClose }: { conversationId: string; path: string; onClose(): void }) {
  const t = useT();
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
  return <aside className="crew-file-pane" style={{ width }} aria-label={t("chatui.filePane.label", { name })}
    onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); onClose(); } }}>
    <div className="crew-file-pane-handle" role="separator" aria-orientation="vertical" aria-label={t("chatui.filePane.resize")} tabIndex={0}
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
      <button type="button" className="icon-button" aria-label={t("chatui.filePane.save")} title={t("chatui.filePane.save")} disabled={save.kind === "saving"} onClick={() => void saveCopy()}><Download size={15} /></button>
      <button type="button" className="icon-button" aria-label={t("crew.preview.showInFolder")} title={t("crew.preview.showInFolder")}
        onClick={() => window.desktop.reveal(conversationId, path).catch((error: Error) => setProblem(error.message))}><FolderOpen size={15} /></button>
      <button type="button" className="icon-button" aria-label={t("chatui.transcript.close")} title={t("chatui.transcript.close")} onClick={onClose}><X size={15} /></button>
    </header>
    {save.kind !== "idle" && <p className="crew-file-pane-status" role="status">
      {save.kind === "saving" ? t("chatui.filePane.saving") : save.kind === "saved" ? t("chatui.filePane.saved", { path: save.path }) : <>{t("chatui.filePane.saveFailed", { problem: save.message })} <button type="button" className="crew-card-link" onClick={() => void saveCopy()}>{t("chatui.filePane.tryAgain")}</button></>}
    </p>}
    <div className="crew-file-pane-body">
      {problem ? <p role="alert" className="text-sm text-muted">{problem}</p>
        : !file ? <p className="text-sm text-muted">{t("crew.preview.loading")}</p>
        : file.image ? <img className="mx-auto max-w-full" src={file.image} alt={name} />
        : file.text !== undefined && isTablePath(path) ? <Table text={file.text} path={path} />
        : <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-6">{file.text}</pre>}
      {file?.truncated && <p className="crew-card-meta mt-2">{t("chatui.filePane.truncated")}</p>}
    </div>
  </aside>;
}
