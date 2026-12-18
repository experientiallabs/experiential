/** Table preview limits: larger tables open as text or in another app. */
export const TABLE_LIMITS = { bytes: 10 * 1024 * 1024, rows: 100_000, columns: 200, cells: 500_000 } as const;

export type ParsedTable = { rows: string[][]; columns: number } | { tooLarge: string };

/** True for files shown as a table. */
export const isTablePath = (path: string) => /\.(csv|tsv)$/i.test(path);

/** Parses CSV (quoted fields, doubled quotes, line breaks inside quotes) or TSV, within TABLE_LIMITS. */
export function parseTable(text: string, separator: "," | "\t"): ParsedTable {
  if (new TextEncoder().encode(text).length > TABLE_LIMITS.bytes) return { tooLarge: "This table is over 10 MB." };
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  let cells = 0;
  let columns = 0;
  const endField = () => { row.push(field); field = ""; };
  const endRow = () => {
    endField();
    columns = Math.max(columns, row.length);
    cells += row.length;
    rows.push(row);
    row = [];
  };
  for (let index = 0; index < text.length; index++) {
    const char = text[index]!;
    if (quoted) {
      if (char === "\"" && text[index + 1] === "\"") { field += "\""; index++; }
      else if (char === "\"") quoted = false;
      else field += char;
      continue;
    }
    if (char === "\"" && field === "") quoted = true;
    else if (char === separator) endField();
    else if (char === "\n" || char === "\r") {
      if (char === "\r" && text[index + 1] === "\n") index++;
      endRow();
      if (rows.length > TABLE_LIMITS.rows) return { tooLarge: "This table has more than 100,000 rows." };
      if (columns > TABLE_LIMITS.columns) return { tooLarge: "This table has more than 200 columns." };
      if (cells > TABLE_LIMITS.cells) return { tooLarge: "This table has more than 500,000 cells." };
    } else field += char;
  }
  if (field !== "" || row.length) endRow();
  if (rows.length > TABLE_LIMITS.rows) return { tooLarge: "This table has more than 100,000 rows." };
  if (columns > TABLE_LIMITS.columns) return { tooLarge: "This table has more than 200 columns." };
  if (cells > TABLE_LIMITS.cells) return { tooLarge: "This table has more than 500,000 cells." };
  return { rows, columns };
}
