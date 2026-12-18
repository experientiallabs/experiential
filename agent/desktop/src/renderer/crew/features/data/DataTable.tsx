/** Rows as a scrollable table: numbers right-aligned, empty cells muted. */
export function DataTable({ columns, rows, label }: { columns: string[]; rows: unknown[][]; label: string }) {
  return <div className="data-table-wrap">
    <table className="data-table" aria-label={label}>
      <thead><tr>{columns.map((column, index) => <th key={index} scope="col">{column}</th>)}</tr></thead>
      <tbody>{rows.map((row, at) => <tr key={at}>{columns.map((_, index) => {
        const value = row[index];
        return <td key={index} data-number={typeof value === "number" ? "" : undefined} data-empty={value === null || value === undefined ? "" : undefined}>
          {value === null || value === undefined ? "null" : typeof value === "number" ? value.toLocaleString("en-US", { maximumFractionDigits: 6 }) : String(value)}
        </td>;
      })}</tr>)}</tbody>
    </table>
  </div>;
}
