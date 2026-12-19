import type { ComputerPlace, Pin } from "../../../main/crew/computer/api.js";
import type { CrewBot } from "../../../shared.js";
import { sameChat, statusOf } from "../automations/logic.js";
import { openPage, useAutomations } from "../automations/store.js";
import { useT } from "../locales/use-locale.js";
import { openProfileTab } from "../slots/profile-tabs.js";

const STATUS_KEYS = { needs: "screen.routines.needs", paused: "screen.routines.paused", running: "screen.routines.running", queued: "screen.routines.queued", on: "screen.routines.on" } as const;

/** Where this bot's routines run: its chat's pin when the person set one, else its Works on. A routine never moves to another computer. */
export function routineSurface(place: ComputerPlace, pin: Pin | null): "mac" | "sandbox" | "pick" | "off" {
  if (pin?.by === "user") return pin.place;
  if (place === "auto") return pin && pin.place !== "off" ? pin.place : "pick";
  return place;
}

/**
 * The bot's scheduled routines in its Screen tab: each with its state (queued, running, needs you),
 * where they run, and the way to make or open schedules. The routines themselves live in Automations.
 */
export function ScreenRoutines({ bot, place, pin }: { bot: CrewBot; place: ComputerPlace; pin: Pin | null }) {
  const t = useT();
  const { snapshot } = useAutomations();
  const chat = { kind: "bot" as const, id: bot.id };
  const mine = (snapshot?.automations ?? []).filter((entry) => entry.kind === "schedule" && sameChat(entry.chat, chat));
  const where = routineSurface(place, pin);
  return <section aria-label={t("screen.routines.title")}>
    <h3>{t("screen.routines.title")}</h3>
    {mine.length ? <ul className="screen-routines">{mine.map((entry) => <li key={entry.id} className="screen-routine">
      <button type="button" className="screen-routine-open" onClick={() => openPage({ panel: entry.id, filter: chat })}>
        <span className="block truncate font-medium">{entry.name}</span>
      </button>
      <span className="shrink-0 text-[11px] text-muted" data-status={statusOf(entry)}>{t(STATUS_KEYS[statusOf(entry)])}</span>
    </li>)}</ul> : <p className="py-1 text-xs text-muted">{t("screen.routines.empty", { name: bot.name })}</p>}
    <p className="py-1 text-[11px] text-muted">{t(`screen.routines.where.${where}`, { name: bot.name })}</p>
    <div className="screen-actions">
      <button type="button" className="button sm" disabled={!snapshot || !!snapshot.problem} onClick={() => openPage({ filter: chat, editing: { kind: "new", chat } })}>{t("screen.routines.create")}</button>
      <button type="button" className="button sm" onClick={() => openProfileTab("automations")}>{t("screen.routines.open")}</button>
    </div>
  </section>;
}
