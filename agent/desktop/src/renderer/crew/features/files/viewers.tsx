import { Component, useEffect, useMemo, useRef, useState, type ErrorInfo, type ReactNode } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import type { FilesPreview, FilesTable } from "../../../../main/crew-features/files-types.js";
import { Markdown } from "../../../components/Markdown.js";
import { Tabs } from "../../../ui/index.js";
import { diffLines, foldUnchanged } from "./diff.js";
import { t as translate, useT } from "../../locales/use-locale.js";

/** The preview pane's viewers, one per kind of file, and the boundary that keeps a broken one contained. */

const MAX_LINES = 5000;

/** Shows "The viewer didn't load" instead of breaking the page when a viewer throws. */
export class ViewerBoundary extends Component<{ children: ReactNode; resetKey: string }, { failed: boolean; key: string }> {
  state = { failed: false, key: this.props.resetKey };
  static getDerivedStateFromError() { return { failed: true }; }
  static getDerivedStateFromProps(props: { resetKey: string }, state: { failed: boolean; key: string }) {
    return props.resetKey === state.key ? null : { failed: false, key: props.resetKey };
  }
  componentDidCatch(error: Error, info: ErrorInfo) { console.error("Files viewer failed", error, info.componentStack); }
  render() {
    return this.state.failed ? <p role="alert" className="files-note">{translate("knowledge.files.viewerFailed")}</p> : this.props.children;
  }
}

/** Source text with line numbers; a line number starts a comment on that line. */
export function LinesViewer({ text, wrap, commentLine }: { text: string; wrap: boolean; commentLine: (line: number) => void }) {
  const t = useT();
  const lines = useMemo(() => text.replace(/\n$/, "").split("\n"), [text]);
  const shown = lines.slice(0, MAX_LINES);
  return <div className="files-lines" data-wrap={wrap ? "" : undefined}>
    {lines.length > MAX_LINES && <p className="files-note">{t("knowledge.files.firstLines", { shown: MAX_LINES, total: lines.length })}</p>}
    <table><tbody>
      {shown.map((line, index) => <tr key={index} data-line={index + 1}>
        <td><button type="button" aria-label={t("knowledge.files.commentLine", { line: String(index + 1) })} title={t("knowledge.files.commentThisLine")} onClick={() => commentLine(index + 1)}>{index + 1}</button></td>
        <td><code>{line || " "}</code></td>
      </tr>)}
    </tbody></table>
  </div>;
}

/** A table with search and sorting by column. */
export function TableViewer({ table, sheet, sheets, sheetIndex, selectSheet }: { table: FilesTable; sheet?: string; sheets?: string[]; sheetIndex?: number; selectSheet?: (index: number) => void }) {
  const t = useT();
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<{ column: number; descending: boolean } | null>(null);
  const [header, ...body] = table.rows;
  const rows = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const found = needle ? body.filter((row) => row.some((cell) => cell.toLowerCase().includes(needle))) : body;
    if (!sort) return found;
    const numeric = found.every((row) => !row[sort.column] || !Number.isNaN(Number(row[sort.column])));
    return [...found].sort((a, b) => {
      const left = a[sort.column] ?? "", right = b[sort.column] ?? "";
      const order = numeric ? Number(left) - Number(right) : left.localeCompare(right, undefined, { numeric: true });
      return sort.descending ? -order : order;
    });
  }, [body, query, sort]);
  const tabs = sheets && sheets.length > 1 && selectSheet && <div className="files-sheets">
    <Tabs label={t("knowledge.files.sheets")} tabs={sheets.map((name, index) => ({ id: String(index), label: name }))} selected={String(sheetIndex ?? 0)} onSelect={(id) => selectSheet(Number(id))} />
  </div>;
  if (!header) return <>{tabs}<p className="files-note">{t("knowledge.files.sheetEmpty")}</p></>;
  const total = Math.max(0, table.totalRows - 1);
  // A column whose filled cells are all numbers reads right-aligned, header included.
  const numericColumns = Array.from({ length: table.columns }, (_value, column) => {
    const filled = body.map((row) => row[column]?.trim() ?? "").filter(Boolean);
    return filled.length > 0 && filled.every((cell) => /^[-+]?[\d,]*\.?\d+%?$/.test(cell));
  });
  return <div className="files-table">
    {tabs}
    <div className="files-table-bar">
      <input type="search" aria-label={t("knowledge.files.searchTable")} placeholder={t("knowledge.files.searchRows")} value={query} onChange={(event) => setQuery(event.target.value)} />
      <span>{sheet && !(sheets && sheets.length > 1) ? t("knowledge.files.rowsSheet", { shown: rows.length, total, columns: table.columns, sheet }) : t("knowledge.files.rows", { shown: rows.length, total, columns: table.columns })}</span>
    </div>
    {table.truncated && <p className="files-note">{t("knowledge.files.truncated")}</p>}
    <div className="files-table-scroll">
      <table>
        <thead><tr>{Array.from({ length: table.columns }, (_value, column) => {
          const active = sort?.column === column;
          return <th key={column} data-number={numericColumns[column] ? "" : undefined} aria-sort={active ? (sort.descending ? "descending" : "ascending") : "none"}>
            <button type="button" onClick={() => setSort(active && sort.descending ? null : { column, descending: active })}>{header[column] ?? ""}</button>
          </th>;
        })}</tr></thead>
        <tbody>{rows.map((row, index) => <tr key={index}>{Array.from({ length: table.columns }, (_value, column) => <td key={column} data-number={numericColumns[column] ? "" : undefined}>{row[column] ?? ""}</td>)}</tr>)}</tbody>
      </table>
    </div>
  </div>;
}

const MAX_MATCHES = 1000;

/** A PDF's text with Find: matches marked, "N of M", previous and next. */
function PdfView({ pages, text }: { pages: number; text: string }) {
  const t = useT();
  const [query, setQuery] = useState("");
  const [current, setCurrent] = useState(0);
  const body = useRef<HTMLPreElement>(null);
  const parts = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return null;
    const out: (string | { match: number; text: string })[] = [];
    const lower = text.toLowerCase();
    let at = 0, count = 0;
    for (let found = lower.indexOf(needle); found !== -1 && count < MAX_MATCHES; found = lower.indexOf(needle, found + needle.length)) {
      out.push(text.slice(at, found), { match: count, text: text.slice(found, found + needle.length) });
      at = found + needle.length; count += 1;
    }
    out.push(text.slice(at));
    return { out, count };
  }, [text, query]);
  useEffect(() => { setCurrent(0); }, [query]);
  useEffect(() => { body.current?.querySelector(`mark[data-match="${current}"]`)?.scrollIntoView({ block: "center" }); }, [current, parts]);
  const count = parts?.count ?? 0;
  const step = (delta: number) => { if (count) setCurrent((current + delta + count) % count); };
  return <div className="files-document">
    <p className="files-note">{t("knowledge.files.pdf", { count: pages })}</p>
    {text ? <>
      <div className="files-find">
        <input type="search" aria-label={t("knowledge.files.find")} placeholder={t("knowledge.files.find")} value={query} onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); step(event.shiftKey ? -1 : 1); } }} />
        {parts && <span className="files-meta">{count ? t(count === MAX_MATCHES ? "knowledge.files.matchMore" : "knowledge.files.match", { current: current + 1, count }) : t("knowledge.files.noMatches")}</span>}
        <button type="button" className="icon-button" aria-label={t("knowledge.files.previousMatch")} disabled={!count} onClick={() => step(-1)}><ChevronUp size={14} /></button>
        <button type="button" className="icon-button" aria-label={t("knowledge.files.nextMatch")} disabled={!count} onClick={() => step(1)}><ChevronDown size={14} /></button>
      </div>
      <pre ref={body} className="files-pdf-text">{parts ? parts.out.map((part, index) => typeof part === "string" ? part
        : <mark key={index} data-match={part.match} data-current={part.match === current ? "" : undefined}>{part.text}</mark>) : text}</pre>
    </> : <p className="files-note">{t("knowledge.files.noPdfText")}</p>}
  </div>;
}

/** What changed between the kept copy and the file now, as one column of added and removed lines. */
export function ChangesViewer({ before, after }: { before: string; after: string }) {
  const t = useT();
  const diff = useMemo(() => diffLines(before, after), [before, after]);
  if (!diff) return <p className="files-note">{t("knowledge.files.tooLong")}</p>;
  if (!diff.some((line) => line.kind !== "same")) return <p className="files-note">{t("knowledge.files.noTextChanges")}</p>;
  const added = diff.filter((line) => line.kind === "added").length, removed = diff.filter((line) => line.kind === "removed").length;
  return <div className="files-lines files-diff" data-wrap="">
    <p className="files-note">{t("knowledge.files.diffSummary", { count: added, removed })}</p>
    <table><tbody>{foldUnchanged(diff).map((line, index) => "fold" in line
      ? <tr key={index} className="files-diff-fold"><td colSpan={3}>{t("knowledge.files.unchanged", { count: line.fold })}</td></tr>
      : <tr key={index} data-kind={line.kind}>
        <td>{line.kind === "added" ? "" : line.before}</td><td>{line.kind === "removed" ? "" : line.after}</td>
        <td><span className="sr-only">{line.kind === "added" ? t("knowledge.files.addedLine") : line.kind === "removed" ? t("knowledge.files.removedLine") : ""}</span><code>{line.text || " "}</code></td>
      </tr>)}</tbody></table>
  </div>;
}

/** The viewer for one preview. */
export function Viewer({ preview, wrap, formatted, commentLine, selectSheet }: { preview: FilesPreview; wrap: boolean; formatted: boolean; commentLine: (line: number) => void; selectSheet: (index: number) => void }) {
  switch (preview.kind) {
    case "markdown":
      return formatted ? <div className="files-markdown"><Markdown content={preview.text} /></div> : <LinesViewer text={preview.text} wrap={wrap} commentLine={commentLine} />;
    case "code": case "text": case "html":
      return <>
        {preview.kind === "html" && <p className="files-note">{translate("knowledge.files.htmlSource")}</p>}
        <LinesViewer text={preview.text} wrap={wrap || preview.kind === "text"} commentLine={commentLine} />
      </>;
    case "image":
      return <div className="files-image"><img src={preview.dataUrl} alt={preview.path} /></div>;
    case "table":
      return <TableViewer table={preview.table} sheet={preview.sheet} sheets={preview.sheets} sheetIndex={preview.sheetIndex} selectSheet={selectSheet} />;
    case "pdf":
      return <PdfView pages={preview.pages} text={preview.text} />;
    case "docx":
      return <article className="files-document files-docx">
        {preview.blocks.map((block, index) => block.heading
          ? <h4 key={index} data-level={block.heading}>{block.text}</h4>
          : <p key={index}>{block.text || " "}</p>)}
      </article>;
    case "none":
      return <p className="files-note">{preview.reason}</p>;
  }
}
