/** The small entry points: the sidebar row, the profile tab and the overlay. */
import type { CrewChat } from "../../../shared.js";
import { AUTOMATIONS_FEATURE, AUTOMATION_EVENTS } from "../../../main/crew/automations/types.js";
import { formatInstant } from "../../../main/crew/automations/schedule.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { Button } from "../../ui/index.js";
import { useCrewFeatureEvent } from "../view.js";
import { AutomationsPage } from "./AutomationsPage.js";
import { PendingSection } from "./Pending.js";
import { problemText, sameChat, statusOf, localTriggerPhrase } from "./logic.js";
import { act, api, closePage, openPage, useAutomations, usePage, useToastBridge } from "./store.js";
import { StatusDot, Switch, ToolRow } from "./ui.js";

/** A bot's or channel's automations and pending check-backs, in its profile. */
export function ProfileTab({ chat, view }: { chat: CrewChat; view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  if (!snapshot) return <p className="text-xs text-muted">{t("autoChat.loading")}</p>;
  const mine = snapshot.automations.filter((entry) => sameChat(entry.chat, chat));
  const report = (error: unknown) => view.report(problemText(error));
  return <>
    <section>
      <h3>{t("automations.title")}</h3>
      {mine.length ? mine.map((entry) => <div key={entry.id} className="flex items-start gap-2 py-1.5">
        <StatusDot status={statusOf(entry)} />
        <button type="button" className="min-w-0 flex-1 text-start" onClick={() => openPage({ panel: entry.id, filter: chat })}>
          <span className="block truncate text-[13px] font-medium">{entry.name}</span>
          <span className="block truncate text-meta text-muted">{entry.needs ? t("automations.status.needs") : !entry.enabled ? t("automations.status.paused")
            : entry.nextAt ? t("automations.surfaces.next", { time: formatInstant(entry.nextAt, snapshot.timeZone, snapshot.now) }) : localTriggerPhrase(entry, snapshot.timeZone, snapshot.now)}</span>
        </button>
        <Switch checked={entry.enabled} label={entry.name} disabled={!!snapshot.problem} onChange={(on) => void act(() => api.setEnabled(entry.id, on)).catch(report)} />
      </div>) : <p className="text-xs text-muted">{t("automations.surfaces.none")}</p>}
      <Button size="sm" className="mt-2" disabled={!!snapshot.problem} onClick={() => openPage({ filter: chat, editing: { kind: "new", chat } })}>{t("automations.newAutomation")}</Button>
    </section>
    <PendingSection chat={chat} view={view} snapshot={snapshot} />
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

/**
 * GP-19: in a bot's settings, the webhooks that start its runs (with their addresses) and what it is
 * waiting on, each opening its place on the Automations page.
 */
export function HooksAndWaits({ chat, view }: { chat: CrewChat; view: CrewView }) {
  const t = useT();
  const { snapshot } = useAutomations();
  if (!snapshot) return <p className="text-xs text-muted">{t("autoChat.loading")}</p>;
  const hooks = snapshot.automations.filter((entry) => sameChat(entry.chat, chat) && entry.kind === "webhook" && entry.webhook);
  const waits = snapshot.waits.filter((wait) => sameChat(wait.chat, chat));
  return <>
    <section aria-label={t("automations.settings.webhooks")}>
      <h3>{t("automations.settings.webhooks")}</h3>
      {hooks.length ? hooks.map((entry) => {
        const address = snapshot.webhookBase ? `${snapshot.webhookBase}/hooks/${entry.webhook!.token}` : null;
        return <div key={entry.id} className="flex items-center gap-2 py-1">
          <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{entry.name}</span>
            {address && <span className="block truncate font-mono text-meta text-muted" title={address}>{address}</span>}</span>
          <Button size="sm" onClick={() => openPage({ panel: entry.id, filter: chat })}>{t("automations.settings.open")}</Button>
        </div>;
      }) : <p className="text-xs text-muted">{t("automations.settings.noWebhooks")}</p>}
    </section>
    {waits.length ? <PendingSection chat={chat} view={view} snapshot={snapshot} />
      : <section><h3>{t("automations.surfaces.pending")}</h3><p className="text-xs text-muted">{t("automations.settings.noWaits")}</p></section>}
  </>;
}
