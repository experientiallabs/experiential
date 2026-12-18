import { ArrowDown, ArrowUp, Copy, Download, Maximize2, Search, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { copyText, saveText, useFlash } from "./api.js";
import { compareCells, textDirection, toCsv } from "./text.js";
import { useT } from "../../locales/use-locale.js";

/** One table cell: what to draw and its plain text (for search, sort and CSV). */
export interface TableCell { node: ReactNode; text: string; align?: "left" | "center" | "right" }
export interface TableData { header: TableCell[]; rows: TableCell[][] }

/** Tables bigger than this get search, sort, CSV and Expand. */
export const LARGE_ROWS = 8;
export const LARGE_COLUMNS = 5;
export function isLargeTable(data: TableData): boolean {
  return data.rows.length > LARGE_ROWS || data.header.length > LARGE_COLUMNS;
}

/** The rows matching `query` (any cell contains it, case-insensitive), sorted by `sort` when given. */
export function viewRows(data: TableData, query: string, sort: { column: number; descending: boolean } | null): TableCell[][] {
  const needle = query.trim().toLowerCase();
  const rows = needle ? data.rows.filter((row) => row.some((cell) => cell.text.toLowerCase().includes(needle))) : [...data.rows];
  if (sort) rows.sort((a, b) => compareCells(a[sort.column]?.text ?? "", b[sort.column]?.text ?? "") * (sort.descending ? -1 : 1));
  return rows;
}

/** The table as CSV text, header first. */
export function tableCsv(data: TableData, rows = data.rows): string {
  return toCsv([data.header.map((cell) => cell.text), ...rows.map((row) => data.header.map((_, index) => row[index]?.text ?? ""))]);
}

function Grid({ data, rows, sort, onSort }: { data: TableData; rows: TableCell[][]; sort: { column: number; descending: boolean } | null; onSort?(column: number): void }) {
  const t = useT();
  return <table className="md-table">
    <thead><tr>{data.header.map((cell, column) => {
      const active = sort?.column === column;
      return <th key={column} style={{ textAlign: cell.align }} dir={textDirection(cell.text) ?? "auto"} aria-sort={active ? (sort.descending ? "descending" : "ascending") : undefined}>
        {onSort
          ? <button type="button" className="md-sort" onClick={() => onSort(column)} aria-label={t("chatui.table.sortBy", { column: cell.text || t("chatui.table.columnN", { n: column + 1 }) })}>
              {cell.node}{active && (sort.descending ? <ArrowDown size={12} aria-hidden /> : <ArrowUp size={12} aria-hidden />)}
            </button>
          : cell.node}
      </th>;
    })}</tr></thead>
    <tbody>{rows.map((row, index) => <tr key={index}>{data.header.map((head, column) => {
      const cell = row[column];
      return <td key={column} style={{ textAlign: cell?.align ?? head.align }} dir={textDirection(cell?.text ?? "") ?? "auto"}>{cell?.node}</td>;
    })}</tr>)}</tbody>
  </table>;
}

function ExpandedTable({ data, onClose }: { data: TableData; onClose(): void }) {
  const t = useT();
  const close = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    close.current?.focus();
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return <div className="md-scrim" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
    <div className="md-dialog" role="dialog" aria-modal="true" aria-label={t("chatui.table.label")}>
      <div className="md-dialog-head">
        <span>{t("chatui.table.label")}</span>
        <button ref={close} type="button" className="md-icon" aria-label={t("chatui.transcript.close")} onClick={onClose}><X size={15} aria-hidden /></button>
      </div>
      <TableTools data={data} expanded />
    </div>
  </div>;
}

function TableTools({ data, expanded }: { data: TableData; expanded?: boolean }) {
  const t = useT();
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<{ column: number; descending: boolean } | null>(null);
  const [open, setOpen] = useState(false);
  const [copied, flashCopy] = useFlash();
  const [saved, flashSave] = useFlash();
  const rows = useMemo(() => viewRows(data, query, sort), [data, query, sort]);
  const onSort = (column: number) => setSort((current) => current?.column !== column ? { column, descending: false } : current.descending ? null : { column, descending: true });
  return <>
    <div className="md-table-bar">
      <label className="md-search">
        <Search size={13} aria-hidden />
        <input type="search" placeholder={t("chatui.table.search")} aria-label={t("chatui.table.search")} value={query} onChange={(event) => setQuery(event.target.value)} />
      </label>
      <span className="md-table-count" aria-live="polite">{t("chatui.table.count", { shown: rows.length, total: data.rows.length, columns: data.header.length })}</span>
      <div className="md-card-actions">
        <button type="button" className="md-action" title={t("chatui.table.copyCsvHint")} aria-label={t("chatui.table.copyCsvHint")} onClick={() => { void copyText(tableCsv(data, rows)).then(flashCopy); }}>
          <Copy size={13} aria-hidden /><span>{copied ?? t("chatui.table.copyCsv")}</span>
        </button>
        <button type="button" className="md-action" title={t("chatui.table.downloadHint")} aria-label={t("chatui.table.downloadHint")} onClick={() => { void saveText("table.csv", tableCsv(data, rows)).then((label) => label && flashSave(label)); }}>
          <Download size={13} aria-hidden /><span>{saved ?? t("chatui.table.download")}</span>
        </button>
        {!expanded && <button type="button" className="md-action" title={t("chatui.table.expand")} aria-label={t("chatui.table.expand")} onClick={() => setOpen(true)}><Maximize2 size={13} aria-hidden /></button>}
      </div>
    </div>
    <div className={expanded ? "md-table-scroll md-table-tall" : "md-table-scroll md-table-capped"}>
      <Grid data={data} rows={rows} sort={sort} onSort={onSort} />
      {rows.length === 0 && <p className="md-empty">{t("chatui.table.noMatch")}</p>}
    </div>
    {open && <ExpandedTable data={data} onClose={() => setOpen(false)} />}
  </>;
}

/** A table from a reply: small ones inline, large ones with search, sort, CSV and Expand. */
export function RichTable({ data }: { data: TableData }) {
  if (!isLargeTable(data)) return <div className="md-table-scroll md-table-inline"><Grid data={data} rows={data.rows} sort={null} /></div>;
  return <div className="md-card md-table-card"><TableTools data={data} /></div>;
}
