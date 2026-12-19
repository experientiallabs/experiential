/** Rows as a scrollable table: numbers right-aligned, empty cells muted. */
export function DataTable({ columns, rows, label }: { columns: string[]; rows: unknown[][]; label: string }) {
  // A column of numbers is right-aligned, its header too, so the label sits over its figures.
  const numeric = columns.map((_, index) => rows.some((row) => typeof row[index] === "number") && rows.every((row) => row[index] === null || row[index] === undefined || typeof row[index] === "number"));
  return <div className="data-table-wrap">
    <table className="data-table" aria-label={label}>
      <thead><tr>{columns.map((column, index) => <th key={index} scope="col" data-number={numeric[index] ? "" : undefined}>{column}</th>)}</tr></thead>
      <tbody>{rows.map((row, at) => <tr key={at}>{columns.map((_, index) => {
        const value = row[index];
        return <td key={index} data-number={typeof value === "number" ? "" : undefined} data-empty={value === null || value === undefined ? "" : undefined}>
          {value === null || value === undefined ? "null" : typeof value === "number" ? value.toLocaleString("en-US", { maximumFractionDigits: 6 }) : String(value)}
        </td>;
      })}</tr>)}</tbody>
    </table>
  </div>;
}
