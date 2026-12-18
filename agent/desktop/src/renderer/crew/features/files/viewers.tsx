import { Component, useMemo, useState, type ErrorInfo, type ReactNode } from "react";
import type { FilesPreview, FilesTable } from "../../../../main/crew-features/files-types.js";
import { Markdown } from "../../../components/Markdown.js";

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
    return this.state.failed ? <p role="alert" className="files-note">The viewer didn't load. Close it and try again.</p> : this.props.children;
  }
}

/** Source text with line numbers; a line number starts a comment on that line. */
export function LinesViewer({ text, wrap, commentLine }: { text: string; wrap: boolean; commentLine: (line: number) => void }) {
  const lines = useMemo(() => text.replace(/\n$/, "").split("\n"), [text]);
  const shown = lines.slice(0, MAX_LINES);
  return <div className="files-lines" data-wrap={wrap ? "" : undefined}>
    {lines.length > MAX_LINES && <p className="files-note">Showing the first {MAX_LINES.toLocaleString()} of {lines.length.toLocaleString()} lines.</p>}
    <table><tbody>
      {shown.map((line, index) => <tr key={index} data-line={index + 1}>
        <td><button type="button" aria-label={`Comment on line ${index + 1}`} title="Comment on this line" onClick={() => commentLine(index + 1)}>{index + 1}</button></td>
        <td><code>{line || " "}</code></td>
      </tr>)}
    </tbody></table>
  </div>;
}

/** A table with search and sorting by column. */
export function TableViewer({ table, sheet, sheets }: { table: FilesTable; sheet?: string; sheets?: string[] }) {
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
  if (!header) return <p className="files-note">This table is empty.</p>;
  const total = Math.max(0, table.totalRows - 1);
  return <div className="files-table">
    <div className="files-table-bar">
      <input type="search" aria-label="Search the table" placeholder="Search rows" value={query} onChange={(event) => setQuery(event.target.value)} />
      <span>{`${rows.length.toLocaleString()} of ${total.toLocaleString()} rows · ${table.columns} columns${sheet ? ` · ${sheet}${sheets && sheets.length > 1 ? ` (1 of ${sheets.length} sheets)` : ""}` : ""}`}</span>
    </div>
    {table.truncated && <p className="files-note">Only the first rows and columns are shown here. Open the file to see all of it.</p>}
    <div className="files-table-scroll">
      <table>
        <thead><tr>{Array.from({ length: table.columns }, (_value, column) => {
          const active = sort?.column === column;
          return <th key={column} aria-sort={active ? (sort.descending ? "descending" : "ascending") : "none"}>
            <button type="button" onClick={() => setSort(active && sort.descending ? null : { column, descending: active })}>{header[column] ?? ""}</button>
          </th>;
        })}</tr></thead>
        <tbody>{rows.map((row, index) => <tr key={index}>{Array.from({ length: table.columns }, (_value, column) => <td key={column}>{row[column] ?? ""}</td>)}</tr>)}</tbody>
      </table>
    </div>
  </div>;
}

/** The viewer for one preview. */
export function Viewer({ preview, wrap, formatted, commentLine }: { preview: FilesPreview; wrap: boolean; formatted: boolean; commentLine: (line: number) => void }) {
  switch (preview.kind) {
    case "markdown":
      return formatted ? <div className="files-markdown"><Markdown content={preview.text} /></div> : <LinesViewer text={preview.text} wrap={wrap} commentLine={commentLine} />;
    case "code": case "text": case "html":
      return <>
        {preview.kind === "html" && <p className="files-note">Shown as source. Open it to see the page in your browser.</p>}
        <LinesViewer text={preview.text} wrap={wrap || preview.kind === "text"} commentLine={commentLine} />
      </>;
    case "image":
      return <div className="files-image"><img src={preview.dataUrl} alt={preview.path} /></div>;
    case "table":
      return <TableViewer table={preview.table} sheet={preview.sheet} sheets={preview.sheets} />;
    case "pdf":
      return <div className="files-document">
        <p className="files-note">{`PDF · ${preview.pages} ${preview.pages === 1 ? "page" : "pages"}. Text only here; open it to see the layout.`}</p>
        {preview.text ? <pre className="files-pdf-text">{preview.text}</pre> : <p className="files-note">No readable text in this PDF.</p>}
      </div>;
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
