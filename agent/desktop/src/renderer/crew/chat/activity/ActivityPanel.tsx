import { useMemo, useState } from "react";
import { X } from "lucide-react";
import type { Turn } from "../../../../shared.js";
import { StepRow } from "./parts.js";
import { ACTIVITY_FILTERS, activityGroups, filterCounts, type ActivityFilter } from "./panel-model.js";
import { useT } from "../../locales/use-locale.js";

const clock = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });

/**
 * Every step of the conversation's turns on screen, newest first and grouped by turn, with
 * filters; each step opens to its input and result. Updates live as `turns` change.
 */
export function ActivityPanel({ conversationId, turns, close }: { conversationId: string; turns: Turn[]; close(): void }) {
  const t = useT();
  const [filter, setFilter] = useState<ActivityFilter>("all");
  const groups = useMemo(() => activityGroups(turns, filter), [turns, filter]);
  const counts = useMemo(() => filterCounts(turns), [turns]);
  return <aside className="crew-fork crew-activity-panel" aria-label={t("chatui.heading.activity")} data-conversation={conversationId}>
    <header className="crew-fork-head">
      <span className="min-w-0 flex-1">
        <span className="block truncate text-[13px] font-semibold">{t("chatui.heading.activity")}</span>
        <span className="block truncate text-[12px] text-muted">{t("chatui.activity.steps", { count: counts.all })}</span>
      </span>
      <button type="button" className="crew-icon" aria-label={t("chatui.activity.close")} onClick={close}><X size={15} /></button>
    </header>
    <div className="crew-activity-filters" role="toolbar" aria-label={t("chatui.activity.show")}>
      {ACTIVITY_FILTERS.map((entry) => <button key={entry.id} type="button" aria-pressed={filter === entry.id} onClick={() => setFilter(entry.id)}>
        {t(entry.label)}{entry.id !== "all" && counts[entry.id] > 0 && <span className="crew-activity-count">{counts[entry.id]}</span>}
      </button>)}
    </div>
    <div className="crew-activity-list">
      {groups.length === 0
        ? <p className="crew-activity-empty">{counts.all === 0 ? t("chatui.activity.empty") : t("chatui.activity.noMatch")}</p>
        : groups.map((group) => <section key={group.turnId} className="crew-activity-group" aria-label={group.title}>
          <header className="crew-activity-group-head">
            <span className="crew-activity-title" title={group.title}>{group.title}</span>
            <span className="crew-act-meta">{group.running ? t("crew.thread.workingLabel") : group.at !== null ? clock.format(group.at) : ""}</span>
          </header>
          <div className="crew-steps">{group.steps.map((step) => <StepRow key={step.id} step={step} running={group.running} />)}</div>
        </section>)}
    </div>
  </aside>;
}
