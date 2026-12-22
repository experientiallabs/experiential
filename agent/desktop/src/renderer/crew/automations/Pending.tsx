/** A bot's or channel's pending work: goals still working and open check-backs and waits, each with Cancel. */
import type { CrewChat } from "../../../shared.js";
import type { AutomationsSnapshot } from "../../../main/crew/automations/types.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { GoalList } from "./Goals.js";
import { problemText, sameChat } from "./logic.js";
import { act, api } from "./store.js";
import { LinkButton } from "./ui.js";

/** Nothing when there is nothing pending. `page` draws it on the Automations page, under the list (U4). */
export function PendingSection({ chat, view, snapshot, page }: { chat: CrewChat; view: CrewView; snapshot: AutomationsSnapshot; page?: boolean }) {
  const t = useT();
  const waits = snapshot.waits.filter((wait) => sameChat(wait.chat, chat));
  const goals = snapshot.goals.filter((goal) => sameChat(goal.chat, chat) && (goal.status === "working" || (goal.endedAt ?? 0) > snapshot.now - 24 * 3_600_000));
  if (!waits.length && !goals.length) return null;
  const report = (error: unknown) => view.report(problemText(error));
  return <section aria-label={t("automations.surfaces.pending")} className={page ? "mt-6" : undefined}>
    <h3 className={page ? "mb-1 px-1.5 text-xs font-semibold text-muted" : undefined}>{t("automations.surfaces.pending")}</h3>
    {goals.length > 0 && <GoalList goals={goals} view={view} now={snapshot.now} timeZone={snapshot.timeZone} compact />}
    {waits.map((wait) => <div key={wait.id} className={`flex items-baseline gap-2 py-1 text-xs ${page ? "px-1.5" : ""}`}>
      <span className="min-w-0 flex-1"><span className="block truncate">{wait.label}</span>
        <span className="block text-meta text-muted">{wait.condition.kind === "time" ? t("automations.surfaces.checksBack", { time: formatInstant(wait.condition.at, snapshot.timeZone, snapshot.now) })
          : t("automations.surfaces.givesUp", { time: formatInstant(wait.endsAt, snapshot.timeZone, snapshot.now) })}{wait.problem ? ` · ${wait.problem}` : ""}</span></span>
      <LinkButton onClick={() => void act(() => api.cancelWait(wait.id)).catch(report)}>{t("common.cancel")}</LinkButton>
    </div>)}
  </section>;
}
