/**
 * GP-58: Home's "Today": what the automations will still do today (routines and check-backs), soonest
 * first, in the viewer's time. Shown only when something is due today; a row opens its automation or chat.
 */
import { Zap, Clock } from "lucide-react";
import { formatInstant, wallClock } from "../../../main/crew/automations/schedule.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { chatName } from "./logic.js";
import { openPage, useAutomations } from "./store.js";

const sameDay = (a: number, b: number, zone: string) => { const x = wallClock(a, zone), y = wallClock(b, zone); return x.year === y.year && x.month === y.month && x.day === y.day; };

export function HomeToday({ view }: { view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  if (!snapshot) return null;
  const { now, timeZone } = snapshot;
  const rows = [
    ...snapshot.automations.flatMap((entry) => entry.enabled && entry.nextAt && entry.nextAt > now && sameDay(entry.nextAt, now, timeZone)
      ? [{ key: `a:${entry.id}`, at: entry.nextAt, title: entry.name, who: chatName(view.roster, entry.chat), icon: <Zap size={14} />, open: () => openPage({ panel: entry.id, view: "list" }) }] : []),
    ...snapshot.waits.flatMap((wait) => wait.condition.kind === "time" && wait.condition.at > now && sameDay(wait.condition.at, now, timeZone)
      ? [{ key: `w:${wait.id}`, at: wait.condition.at, title: wait.label, who: chatName(view.roster, wait.chat), icon: <Clock size={14} />, open: () => view.select(wait.chat) }] : []),
  ].sort((a, b) => a.at - b.at).slice(0, 6);
  if (!rows.length) return null;
  return <div className="crew-home-block" role="region" aria-label={t("automations.home.today")}>
    <div className="crew-home-blockhead"><h2>{t("automations.home.today")}</h2></div>
    <ul>{rows.map((row) => <li key={row.key}>
      <button type="button" className="crew-home-row" onClick={row.open}>
        <span className="crew-home-today-mark" aria-hidden="true">{row.icon}</span>
        <span className="crew-home-row-title">{row.title}<span> · {row.who}</span></span>
        <span className="crew-home-row-meta">{formatInstant(row.at, timeZone, now).replace(/^today /, "")}</span>
      </button>
    </li>)}</ul>
  </div>;
}
