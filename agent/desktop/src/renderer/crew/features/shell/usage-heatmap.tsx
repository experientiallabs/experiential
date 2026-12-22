import type { RunRecord } from "../../../../main/crew-features/shell/index.js";
import { currentLocale, useT } from "../../locales/use-locale.js";
import { formatCredits } from "./api.js";
import { heatOf } from "./spend-period.js";

const locale = () => currentLocale() === "pt-br" ? "pt-BR" : currentLocale();
/** Monday first: a weekday's short name in the window's language. */
const dayName = (day: number) => new Intl.DateTimeFormat(locale(), { weekday: "short" }).format(new Date(2026, 5, 15 + day));
const hourName = (hour: number) => new Intl.DateTimeFormat(locale(), { hour: "numeric" }).format(new Date(2026, 5, 15, hour));

/** When in the week the period's credits went: weekday by hour, darker for more. One summary line names the busiest hour. */
export function UsageHeatmap({ runs }: { runs: readonly RunRecord[] }) {
  const t = useT();
  const heat = heatOf(runs);
  if (!heat.busiest) return null;
  const busiest = t("roster.usage.busiest", { day: dayName(heat.busiest.day), hour: hourName(heat.busiest.hour), credits: formatCredits(heat.busiest.credits) });
  return <div className="crew-usage-heat-wrap" role="group" aria-label={t("roster.usage.heatmap")}>
    <h4>{t("roster.usage.heatmap")}</h4>
    <div className="crew-usage-heat" role="img" aria-label={busiest}>
      {heat.cells.map((row, day) => <div className="crew-usage-heat-row" key={day}>
        <span className="crew-usage-heat-day" aria-hidden>{dayName(day)}</span>
        {row.map((credits, hour) => <i key={hour} title={credits > 0 ? `${dayName(day)} ${hourName(hour)}: ${formatCredits(credits)}` : undefined}
          style={{ ["--heat" as string]: heat.max > 0 ? `${Math.round((credits / heat.max) * 100)}%` : "0%" }} data-empty={credits > 0 ? undefined : ""} />)}
      </div>)}
    </div>
    <p className="crew-shell-hint">{busiest}</p>
  </div>;
}
