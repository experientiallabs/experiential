/** The small entry points: the sidebar row, the profile tab and the overlay. */
import { Zap } from "lucide-react";
import type { CrewChat } from "../../../shared.js";
import { AUTOMATIONS_FEATURE, AUTOMATION_EVENTS } from "../../../main/crew/automations/types.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { Button } from "../../ui/index.js";
import { useCrewFeatureEvent } from "../view.js";
import { AutomationsPage } from "./AutomationsPage.js";
import { GoalList } from "./Goals.js";
import { problemText, sameChat, sidebarPreview, statusOf, triggerPhrase } from "./logic.js";
import { act, api, closePage, openPage, useAutomations, usePage, useToastBridge } from "./store.js";
import { LinkButton, StatusDot, Switch, ToolRow } from "./ui.js";

export function SidebarEntry() {
  const t = useT();
  const { snapshot } = useAutomations();
  const { open } = usePage();
  const needs = snapshot?.automations.filter((entry) => entry.needs).length ?? 0;
  const preview = snapshot ? sidebarPreview(snapshot, snapshot.now) : null;
  // The Tools group: Automations here, Saved workflows (its own slot) right under it.
  return <section className="crew-section" aria-label={t("automations.tools")}>
    <div className="sidebar-group-heading"><h2 className="pl-2">{t("automations.tools")}</h2></div>
    <ToolRow icon={<Zap size={16} />} label={t("automations.title")} current={open} onClick={() => openPage({ filter: null, panel: null })}
      meta={needs > 0 ? <span className="text-warning" aria-label={t("automations.surfaces.needYou", { count: needs })}>{t("automations.status.needs")}</span> : preview} />
  </section>;
}

/** A bot's or channel's automations and pending check-backs, in its profile. */
export function ProfileTab({ chat, view }: { chat: CrewChat; view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  if (!snapshot) return <p className="text-xs text-muted">{t("autoChat.loading")}</p>;
  const mine = snapshot.automations.filter((entry) => sameChat(entry.chat, chat));
  const waits = snapshot.waits.filter((wait) => sameChat(wait.chat, chat));
  const goals = snapshot.goals.filter((goal) => sameChat(goal.chat, chat) && (goal.status === "working" || (goal.endedAt ?? 0) > snapshot.now - 24 * 3_600_000));
  const report = (error: unknown) => view.report(problemText(error));
  return <>
    <section>
      <h3>{t("automations.title")}</h3>
      {mine.length ? mine.map((entry) => <div key={entry.id} className="flex items-start gap-2 py-1.5">
        <StatusDot status={statusOf(entry)} />
        <button type="button" className="min-w-0 flex-1 text-start" onClick={() => openPage({ panel: entry.id, filter: chat })}>
          <span className="block truncate text-[13px] font-medium">{entry.name}</span>
          <span className="block truncate text-[11px] text-muted">{entry.needs ? t("automations.status.needs") : !entry.enabled ? t("automations.status.paused")
            : entry.nextAt ? t("automations.surfaces.next", { time: formatInstant(entry.nextAt, snapshot.timeZone, snapshot.now) }) : triggerPhrase(entry, snapshot.timeZone)}</span>
        </button>
        <Switch checked={entry.enabled} label={entry.name} disabled={!!snapshot.problem} onChange={(on) => void act(() => api.setEnabled(entry.id, on)).catch(report)} />
      </div>) : <p className="text-xs text-muted">{t("automations.surfaces.none")}</p>}
      <Button size="sm" className="mt-2" disabled={!!snapshot.problem} onClick={() => openPage({ filter: chat, editing: { kind: "new", chat } })}>{t("automations.newAutomation")}</Button>
    </section>
    {(waits.length > 0 || goals.length > 0) && <section>
      <h3>{t("automations.surfaces.pending")}</h3>
      {goals.length > 0 && <GoalList goals={goals} view={view} now={snapshot.now} timeZone={snapshot.timeZone} compact />}
      {waits.map((wait) => <div key={wait.id} className="flex items-baseline gap-2 py-1 text-xs">
        <span className="min-w-0 flex-1"><span className="block truncate">{wait.label}</span>
          <span className="block text-[11px] text-muted">{wait.condition.kind === "time" ? t("automations.surfaces.checksBack", { time: formatInstant(wait.condition.at, snapshot.timeZone, snapshot.now) })
            : t("automations.surfaces.givesUp", { time: formatInstant(wait.endsAt, snapshot.timeZone, snapshot.now) })}{wait.problem ? ` · ${wait.problem}` : ""}</span></span>
        <LinkButton onClick={() => void act(() => api.cancelWait(wait.id)).catch(report)}>{t("common.cancel")}</LinkButton>
      </div>)}
    </section>}
  </>;
}

/** Always mounted: listens for the host's open/open-chat/problem events, draws the page and hands notes to the toast. */
export function Overlay({ view }: { view: CrewView }) {
  const { open } = usePage();
  useCrewFeatureEvent(AUTOMATIONS_FEATURE, AUTOMATION_EVENTS.open, (payload) => {
    const id = payload && typeof payload === "object" && typeof (payload as { automationId?: unknown }).automationId === "string" ? (payload as { automationId: string }).automationId : null;
    openPage({ panel: id });
  });
  useCrewFeatureEvent(AUTOMATIONS_FEATURE, "open-chat", (payload) => {
    const chat = payload as CrewChat | null;
    if (chat && (chat.kind === "bot" || chat.kind === "channel") && typeof chat.id === "string") { view.select({ kind: chat.kind, id: chat.id }); closePage(); }
  });
  useCrewFeatureEvent(AUTOMATIONS_FEATURE, "problem", (payload) => { if (typeof payload === "string") view.report(payload); });
  useToastBridge();
  return open ? <AutomationsPage view={view} /> : null;
}
