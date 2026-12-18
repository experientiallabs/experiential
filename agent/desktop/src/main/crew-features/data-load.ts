/**
 * Readers that turn a data file into rows for the data tools: CSV/TSV (quoted fields, a header
 * row), JSON (an array of objects, or an object holding one) and JSON Lines. Each is bounded in
 * rows and columns; column types are inferred from the values.
 */

export const LOAD_MAX_ROWS = 500_000;
export const LOAD_MAX_COLUMNS = 200;

export type ColumnType = "INTEGER" | "REAL" | "TEXT";
export interface Dataset { columns: string[]; types: ColumnType[]; rows: (string | number | null)[][]; truncated: boolean }

/** Column names a table can use: letters, digits and underscores, unique, never empty. */
export function columnNames(header: readonly string[]): string[] {
  const seen = new Set<string>();
  return header.map((raw, index) => {
    let name = raw.trim().toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 60) || `column_${index + 1}`;
    if (/^[0-9]/.test(name)) name = `c_${name}`;
    let unique = name;
    for (let n = 2; seen.has(unique); n += 1) unique = `${name}_${n}`;
    seen.add(unique);
    return unique;
  });
}

const INTEGER = /^[+-]?\d{1,15}$/;
const REAL = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;

/** Types each column from its values (empty cells do not count) and converts the cells. */
export function typed(columns: string[], raw: (string | null)[][], truncated: boolean): Dataset {
  const types: ColumnType[] = columns.map((_, index) => {
    let kind: ColumnType = "INTEGER";
    let any = false;
    for (const row of raw) {
      const value = row[index];
      if (value === null || value === undefined || value === "") continue;
      any = true;
      if (kind === "INTEGER" && !INTEGER.test(value)) kind = "REAL";
      if (kind === "REAL" && !REAL.test(value)) { kind = "TEXT"; break; }
    }
    return any ? kind : "TEXT";
  });
  const rows = raw.map((row) => columns.map((_, index) => {
    const value = row[index];
    if (value === null || value === undefined || value === "") return null;
    return types[index] === "TEXT" ? value : Number(value);
  }));
  return { columns, types, rows, truncated };
}

/** Parses delimited text; the first row names the columns. */
export function parseCsv(text: string, delimiter: string): Dataset {
  const records: string[][] = [];
  let row: string[] = [], field = "", quoted = false, truncated = false;
  const endRow = () => {
    row.push(field); field = "";
    if (!(row.length === 1 && row[0] === "")) {
      if (records.length > LOAD_MAX_ROWS) truncated = true;
      else records.push(row);
    }
    row = [];
  };
  const body = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  for (let index = 0; index < body.length && !truncated; index += 1) {
    const char = body[index]!;
    if (quoted) {
      if (char === '"') {
        if (body[index + 1] === '"') { field += '"'; index += 1; } else quoted = false;
      } else field += char;
    } else if (char === '"' && field === "") quoted = true;
    else if (char === delimiter) { row.push(field); field = ""; }
    else if (char === "\n") endRow();
    else if (char === "\r") { if (body[index + 1] !== "\n") endRow(); }
    else field += char;
  }
  if (quoted && !truncated) throw new Error("The file has a quote that never closes.");
  if (!truncated && (field !== "" || row.length)) endRow();
  const [header, ...data] = records;
  if (!header) throw new Error("The file is empty.");
  if (header.length > LOAD_MAX_COLUMNS) throw new Error(`Tables are limited to ${LOAD_MAX_COLUMNS} columns.`);
  return typed(columnNames(header), data, truncated);
}

/** The delimiter of a CSV: the commonest of comma, semicolon and tab in its first line. */
export function sniffDelimiter(text: string): string {
  const first = text.slice(0, Math.max(0, text.indexOf("\n")) || text.length);
  const counts = [",", ";", "\t"].map((mark) => [mark, first.split(mark).length - 1] as const);
  return counts.reduce((best, entry) => (entry[1] > best[1] ? entry : best))[0];
}

function cell(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}

/** Rows of objects into a dataset: the columns are every key seen, in order of appearance. */
export function fromObjects(objects: unknown[]): Dataset {
  const keys: string[] = [];
  const seen = new Set<string>();
  const truncated = objects.length > LOAD_MAX_ROWS;
  const kept = objects.slice(0, LOAD_MAX_ROWS).map((entry) => (entry && typeof entry === "object" && !Array.isArray(entry) ? entry as Record<string, unknown> : { value: entry }));
  for (const object of kept) for (const key of Object.keys(object)) {
    if (!seen.has(key)) {
      if (keys.length >= LOAD_MAX_COLUMNS) throw new Error(`Tables are limited to ${LOAD_MAX_COLUMNS} columns.`);
      seen.add(key);
      keys.push(key);
    }
  }
  if (!keys.length) throw new Error("The file has no records.");
  return typed(columnNames(keys), kept.map((object) => keys.map((key) => cell(object[key]))), truncated);
}

/** JSON: an array of records, or an object whose one array property holds them. */
export function parseJson(text: string): Dataset {
  let value: unknown;
  try { value = JSON.parse(text); } catch { throw new Error("The file is not valid JSON."); }
  if (!Array.isArray(value) && value && typeof value === "object") {
    const arrays = Object.values(value).filter(Array.isArray);
    value = arrays.length === 1 ? arrays[0] : [value];
  }
  if (!Array.isArray(value)) throw new Error("The JSON holds no list of records.");
  return fromObjects(value);
}

/** JSON Lines: one record per line. */
export function parseJsonLines(text: string): Dataset {
  const objects: unknown[] = [];
  for (const [index, line] of text.split(/\r?\n/).entries()) {
    if (!line.trim()) continue;
    if (objects.length > LOAD_MAX_ROWS) break;
    try { objects.push(JSON.parse(line)); } catch { throw new Error(`Line ${index + 1} is not valid JSON.`); }
  }
  return fromObjects(objects);
}

/** A table of strings (a spreadsheet sheet) whose first row is the header. */
export function fromGrid(grid: string[][]): Dataset {
  const [header, ...data] = grid;
  if (!header) throw new Error("The sheet is empty.");
  return typed(columnNames(header), data, false);
}
