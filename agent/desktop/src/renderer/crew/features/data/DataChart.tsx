import { useLayoutEffect, useRef, useState } from "react";
import type { ChartSpec } from "../../../../main/crew-features/data-tools.js";
import { useT } from "../../locales/use-locale.js";

/** The width drawn before the card is measured (and in a static render). */
const WIDTH = 560;
const HEIGHT = 220;
const PAD = { top: 12, right: 12, bottom: 36, left: 48 };

/** A compact number for an axis: 1.2k, 3.4M. */
export function shortNumber(value: number): string {
  const size = Math.abs(value);
  if (size >= 1e9) return `${+(value / 1e9).toFixed(1)}B`;
  if (size >= 1e6) return `${+(value / 1e6).toFixed(1)}M`;
  if (size >= 1e3) return `${+(value / 1e3).toFixed(1)}k`;
  return `${+value.toFixed(2)}`;
}

/** Round axis ticks from 0 (or the minimum, when values go below 0) to the maximum. */
export function ticks(min: number, max: number, count = 4): number[] {
  const low = Math.min(0, min);
  const span = max - low || 1;
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((factor) => factor * power).find((candidate) => candidate >= raw) ?? raw;
  const start = Math.floor(low / step) * step;
  const out: number[] = [];
  for (let value = start; value <= max + step * 0.001; value += step) out.push(+value.toFixed(10));
  if (out.at(-1)! < max) out.push(+(out.at(-1)! + step).toFixed(10));
  return out;
}

/** A bar or line chart of the view's first column (x) against its second (y), drawn as inline SVG. */
export function DataChart({ chart, rows, title }: { chart: ChartSpec; rows: unknown[][]; title: string }) {
  const t = useT();
  const figure = useRef<HTMLElement>(null);
  // Drawn in CSS pixels at the card's own width, so ticks stay 12px and strokes stay 2px at any width.
  const [width, setWidth] = useState(WIDTH);
  useLayoutEffect(() => {
    const node = figure.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => { const next = Math.round(node.getBoundingClientRect().width); if (next > 0) setWidth(next); });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  const WIDTH_PX = width;
  const points = rows.flatMap((row) => typeof row[1] === "number" && Number.isFinite(row[1]) ? [{ label: row[0] === null ? t("sharing.data.empty") : String(row[0]), value: row[1] }] : []);
  if (!points.length) return <p className="data-meta">{t("sharing.data.noNumbers")}</p>;
  const scale = ticks(Math.min(...points.map((point) => point.value)), Math.max(...points.map((point) => point.value)));
  const low = scale[0]!, high = scale.at(-1)!;
  const plotWidth = WIDTH_PX - PAD.left - PAD.right, plotHeight = HEIGHT - PAD.top - PAD.bottom;
  const y = (value: number) => PAD.top + plotHeight - ((value - low) / (high - low || 1)) * plotHeight;
  const band = plotWidth / points.length;
  const x = (index: number) => PAD.left + band * index + band / 2;
  const labelEvery = Math.max(1, Math.ceil(points.length / Math.max(2, Math.floor(plotWidth / 72))));
  const yLabel = chart.agg ? (chart.agg === "count" ? t("sharing.data.count") : t("sharing.data.aggOf", { agg: chart.agg, y: chart.y })) : chart.y;
  // The caption only adds something when the title does not already name what is plotted.
  const caption = !(title.toLowerCase().includes(chart.y.toLowerCase()) && title.toLowerCase().includes(chart.x.toLowerCase()));
  return <figure ref={figure} className="data-chart">
    <svg viewBox={`0 0 ${WIDTH_PX} ${HEIGHT}`} width={WIDTH_PX} height={HEIGHT} role="img" aria-label={t(chart.type === "bar" ? "sharing.data.chart.bar" : "sharing.data.chart.line", { title, y: yLabel, x: chart.x })}>
      {scale.map((tick) => <g key={tick}>
        <line className="data-chart-grid" x1={PAD.left} x2={WIDTH_PX - PAD.right} y1={y(tick)} y2={y(tick)} />
        <text className="data-chart-tick" x={PAD.left - 6} y={y(tick)} dy="0.32em" textAnchor="end">{shortNumber(tick)}</text>
      </g>)}
      {chart.type === "bar"
        ? points.map((point, index) => {
          const top = y(Math.max(point.value, 0)), bottom = y(Math.min(point.value, 0));
          return <rect key={index} className="data-chart-bar" x={x(index) - Math.min(band * 0.35, 28)} width={Math.min(band * 0.7, 56)} y={top} height={Math.max(1, bottom - top)}>
            <title>{`${point.label}: ${point.value.toLocaleString("en-US")}`}</title>
          </rect>;
        })
        : <>
          <polyline className="data-chart-line" points={points.map((point, index) => `${x(index)},${y(point.value)}`).join(" ")} />
          {points.length <= 60 && points.map((point, index) => <circle key={index} className="data-chart-dot" cx={x(index)} cy={y(point.value)} r={3}>
            <title>{`${point.label}: ${point.value.toLocaleString("en-US")}`}</title>
          </circle>)}
        </>}
      {points.map((point, index) => index % labelEvery === 0 && <text key={index} className="data-chart-tick" x={x(index)} y={HEIGHT - PAD.bottom + 16} textAnchor="middle">
        {point.label.length > 12 ? `${point.label.slice(0, 11)}…` : point.label}
      </text>)}
    </svg>
    {caption && <figcaption className="data-meta">{t("sharing.data.by", { y: yLabel, x: chart.x })}</figcaption>}
  </figure>;
}
