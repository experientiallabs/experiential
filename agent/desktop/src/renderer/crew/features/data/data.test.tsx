import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { DataChart, shortNumber, ticks } from "./DataChart.js";
import { DataTable } from "./DataTable.js";

it("picks round axis ticks and compact labels", () => {
  expect(ticks(3, 7)).toEqual([0, 2, 4, 6, 8]);
  expect(ticks(-5, 10)).toEqual([-5, 0, 5, 10]);
  expect(shortNumber(1250)).toBe("1.3k");
  expect(shortNumber(2_000_000)).toBe("2M");
});

it("draws a bar chart with one bar per point, and a line chart", () => {
  const rows = [["North", 7], ["South", 6], ["East", null]];
  const bars = renderToStaticMarkup(<DataChart chart={{ type: "bar", x: "region", y: "units", agg: "sum" }} rows={rows} title="Units" />);
  expect(bars.match(/<rect/g)).toHaveLength(2);
  expect(bars).toContain('aria-label="Units: bar chart of sum of units by region"');
  const line = renderToStaticMarkup(<DataChart chart={{ type: "line", x: "month", y: "units" }} rows={rows} title="Units" />);
  expect(line).toContain("<polyline");
  expect(renderToStaticMarkup(<DataChart chart={{ type: "bar", x: "a", y: "b" }} rows={[["x", "y"]]} title="T" />)).toContain("No numbers to chart.");
});

it("renders a table with numbers right-aligned and nulls marked", () => {
  const html = renderToStaticMarkup(<DataTable columns={["a", "b"]} rows={[[1234.5, null]]} label="t" />);
  expect(html).toContain('data-number="">1,234.5</td>');
  expect(html).toContain('data-empty="">null</td>');
});
