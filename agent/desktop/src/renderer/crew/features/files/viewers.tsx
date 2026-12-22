import { Component, useEffect, useMemo, useRef, useState, type ErrorInfo, type ReactNode } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, ChevronUp, ZoomIn, ZoomOut } from "lucide-react";
import type { FilesPreview, FilesTable } from "../../../../main/crew-features/files-types.js";
import { Markdown } from "../../../components/Markdown.js";
import { Button, IconButton, Tabs } from "../../../ui/index.js";
import { highlightCode } from "../../chat/markdown/highlight.js";
import { HtmlPreview } from "../../chat/markdown/HtmlPreview.js";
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

/**
 * Highlighted HTML split into lines: every span still open at a line break is closed there and
 * opened again on the next line, so each line stands alone in its row.
 */
export function highlightedLines(html: string): string[] {
  const lines: string[] = [];
  const open: string[] = [];
  let line = "";
  for (const part of html.split(/(<span[^>]*>|<\/span>|\n)/)) {
    if (!part) continue;
    if (part === "\n") { lines.push(line + "</span>".repeat(open.length)); line = open.join(""); }
    else if (part.startsWith("<span")) { open.push(part); line += part; }
    else if (part === "</span>") { open.pop(); line += part; }
    else line += part;
  }
  lines.push(line + "</span>".repeat(open.length));
  return lines;
}

/** Source text with line numbers, coloured for code; a line number starts a comment on that line. */
export function LinesViewer({ text, wrap, commentLine, language }: { text: string; wrap: boolean; commentLine: (line: number) => void; language?: string }) {
  const t = useT();
  const lines = useMemo(() => text.replace(/\n$/, "").split("\n"), [text]);
  const coloured = useMemo(() => {
    if (!language) return null;
    const html = highlightCode(text.replace(/\n$/, ""), language);
    return html === null ? null : highlightedLines(html);
  }, [text, language]);
  const shown = lines.slice(0, MAX_LINES);
  return <div className="files-lines" data-wrap={wrap ? "" : undefined}>
    {lines.length > MAX_LINES && <p className="files-note">{t("knowledge.files.firstLines", { shown: MAX_LINES, total: lines.length })}</p>}
    <table><tbody>
      {shown.map((line, index) => <tr key={index} data-line={index + 1}>
        <td><button type="button" aria-label={t("knowledge.files.commentLine", { line: String(index + 1) })} title={t("knowledge.files.commentThisLine")} onClick={() => commentLine(index + 1)}>{index + 1}</button></td>
        <td>{coloured?.[index] !== undefined && coloured[index] ? <code className="hljs" dangerouslySetInnerHTML={{ __html: coloured[index]! }} /> : <code>{line || " "}</code>}</td>
      </tr>)}
    </tbody></table>
  </div>;
}

/** A table with search and sorting by column. */
/** Rows as CSV text: cells with a comma, quote or line break are quoted. */
export function rowsCsv(rows: string[][]): string {
  const cell = (value: string) => /[",\r\n]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
  return rows.map((row) => row.map(cell).join(",")).join("\n");
}

/** What a table offers beyond reading it: Copy as CSV and Save as CSV. */
export interface TableActions { copyCsv(text: string): void; saveCsv(): void }

export function TableViewer({ table, sheet, sheets, sheetIndex, selectSheet, actions }: { table: FilesTable; sheet?: string; sheets?: string[]; sheetIndex?: number; selectSheet?: (index: number) => void; actions?: TableActions }) {
  const t = useT();
  const [query, setQuery] = useState("");
  const [wrap, setWrap] = useState(false);
  const [expanded, setExpanded] = useState(false);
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
    <div className="files-view-toggles">
      <button type="button" aria-pressed={wrap} onClick={() => setWrap(!wrap)}>{t(wrap ? "knowledge.files.noWrap" : "knowledge.files.wrap")}</button>
      <button type="button" aria-pressed={expanded} onClick={() => setExpanded(!expanded)}>{t(expanded ? "knowledge.files.tableCollapse" : "knowledge.files.tableExpand")}</button>
      {actions && <button type="button" onClick={() => actions.copyCsv(rowsCsv([header, ...rows]))}>{t("knowledge.files.copyCsv")}</button>}
      {actions && <button type="button" onClick={actions.saveCsv}>{t("knowledge.files.saveCsv")}</button>}
    </div>
    {table.truncated && <p className="files-note">{t("knowledge.files.truncated")}</p>}
    <div className="files-table-scroll" data-wrap={wrap ? "" : undefined} data-expanded={expanded ? "" : undefined}>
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

const PDF_ZOOMS = [0.75, 1, 1.25, 1.5, 2];

/**
 * A PDF's text, one page at a time when its pages can be told apart: Page N of M, previous and
 * next, zoom and Fit, and Find across every page (matches marked, "N of M", previous and next).
 */
function PdfView({ pages, text, pageTexts }: { pages: number; text: string; pageTexts?: string[] }) {
  const t = useT();
  const [query, setQuery] = useState("");
  const [current, setCurrent] = useState(0);
  const [page, setPage] = useState(0);
  const [zoom, setZoom] = useState(1);
  const body = useRef<HTMLPreElement>(null);
  const paged = !!pageTexts && pageTexts.length > 1;
  const sources = paged ? pageTexts : [text];
  // Every match in the document, with the page it is on.
  const matches = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return null;
    const found: { page: number; at: number }[] = [];
    sources.forEach((source, index) => {
      const lower = source.toLowerCase();
      for (let at = lower.indexOf(needle); at !== -1 && found.length < MAX_MATCHES; at = lower.indexOf(needle, at + needle.length)) found.push({ page: index, at });
    });
    return { found, length: needle.length };
  }, [sources, query]);
  useEffect(() => { setCurrent(0); }, [query]);
  const count = matches?.found.length ?? 0;
  useEffect(() => { const match = matches?.found[current]; if (match) setPage(match.page); }, [current, matches]);
  useEffect(() => { body.current?.querySelector("mark[data-current]")?.scrollIntoView({ block: "center" }); }, [current, matches, page]);
  const shownIndex = paged ? page : 0;
  const shown = sources[shownIndex] ?? "";
  const parts = useMemo(() => {
    if (!matches) return null;
    const out: (string | { match: number; text: string })[] = [];
    let at = 0;
    matches.found.forEach((match, index) => {
      if (match.page !== shownIndex) return;
      out.push(shown.slice(at, match.at), { match: index, text: shown.slice(match.at, match.at + matches.length) });
      at = match.at + matches.length;
    });
    out.push(shown.slice(at));
    return out;
  }, [matches, shown, shownIndex]);
  const step = (delta: number) => { if (count) setCurrent((current + delta + count) % count); };
  const zoomIndex = PDF_ZOOMS.indexOf(zoom);
  return <div className="files-document">
    <p className="files-note">{t("knowledge.files.pdf", { count: pages })}</p>
    {text ? <>
      <div className="files-find">
        <input type="search" aria-label={t("knowledge.files.find")} placeholder={t("knowledge.files.find")} value={query} onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); step(event.shiftKey ? -1 : 1); } }} />
        {matches && <span className="files-meta">{count ? t(count === MAX_MATCHES ? "knowledge.files.matchMore" : "knowledge.files.match", { current: current + 1, count }) : t("knowledge.files.noMatches")}</span>}
        <button type="button" className="icon-button" aria-label={t("knowledge.files.previousMatch")} disabled={!count} onClick={() => step(-1)}><ChevronUp size={14} /></button>
        <button type="button" className="icon-button" aria-label={t("knowledge.files.nextMatch")} disabled={!count} onClick={() => step(1)}><ChevronDown size={14} /></button>
      </div>
      <div className="files-pdf-bar">
        {paged && <>
          <IconButton label={t("knowledge.files.pdfPrevious")} icon={<ChevronLeft size={14} />} disabled={page === 0} onClick={() => setPage(page - 1)} />
          <span className="files-meta" aria-live="polite">{t("knowledge.files.pdfPage", { page: page + 1, count: pageTexts!.length })}</span>
          <IconButton label={t("knowledge.files.pdfNext")} icon={<ChevronRight size={14} />} disabled={page >= pageTexts!.length - 1} onClick={() => setPage(page + 1)} />
        </>}
        <span className="flex-1" />
        <IconButton label={t("ui.zoomOut")} icon={<ZoomOut size={14} />} disabled={zoomIndex <= 0} onClick={() => setZoom(PDF_ZOOMS[zoomIndex - 1]!)} />
        <span className="files-meta">{Math.round(zoom * 100)}%</span>
        <IconButton label={t("ui.zoomIn")} icon={<ZoomIn size={14} />} disabled={zoomIndex >= PDF_ZOOMS.length - 1} onClick={() => setZoom(PDF_ZOOMS[zoomIndex + 1]!)} />
        <Button size="sm" disabled={zoom === 1} onClick={() => setZoom(1)}>{t("knowledge.files.pdfFit")}</Button>
      </div>
      <pre ref={body} className="files-pdf-text" data-page={paged ? page + 1 : undefined} style={{ fontSize: `calc(var(--text-body) * ${zoom})` }}>{parts ? parts.map((part, index) => typeof part === "string" ? part
        : <mark key={index} data-match={part.match} data-current={part.match === current ? "" : undefined}>{part.text}</mark>) : shown}</pre>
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

/** The extension a code file is coloured by. */
const extensionOf = (path: string) => path.includes(".") ? path.slice(path.lastIndexOf(".") + 1).toLowerCase() : "";

/** The viewer for one preview. */
export function Viewer({ preview, wrap, formatted, commentLine, selectSheet, tableActions, reload }: {
  preview: FilesPreview; wrap: boolean; formatted: boolean; commentLine: (line: number) => void; selectSheet: (index: number) => void;
  tableActions?: TableActions; reload?: number;
}) {
  switch (preview.kind) {
    case "markdown":
      return formatted ? <div className="files-markdown"><Markdown content={preview.text} /></div> : <LinesViewer text={preview.text} wrap={wrap} commentLine={commentLine} language="markdown" />;
    case "html":
      // The page drawn in a sandboxed frame (no scripts, no network), or its source.
      return <div className="files-html"><HtmlPreview key={reload ?? 0} html={preview.text} title={preview.path.split("/").at(-1) ?? preview.path} embedded /></div>;
    case "code": case "text":
      return <LinesViewer text={preview.text} wrap={wrap || preview.kind === "text"} commentLine={commentLine} language={preview.kind === "code" ? extensionOf(preview.path) : undefined} />;
    case "image":
      return <div className="files-image"><img src={preview.dataUrl} alt={preview.path} /></div>;
    case "table":
      return <TableViewer table={preview.table} sheet={preview.sheet} sheets={preview.sheets} sheetIndex={preview.sheetIndex} selectSheet={selectSheet} actions={tableActions} />;
    case "pdf":
      return <PdfView pages={preview.pages} text={preview.text} pageTexts={preview.pageTexts} />;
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
