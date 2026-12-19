import { useCallback, useEffect, useState } from "react";
import type { CrewChat } from "../../../../shared.js";
import type { CalendarFeed, CalendarSource } from "../../../../main/crew-features/meetings-calendar.js";
import { SettingsGroup, SettingsRow } from "../../../components/SettingsSections.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { Select, SwitchRow } from "../shell/controls.js";
import { meetingsApi, meetingsPage, message } from "./state.js";

const chatValue = (chat: CrewChat | null) => (chat ? `${chat.kind}:${chat.id}` : "");
const sourceValue = (connectorId: string, tool: string) => (connectorId && tool ? `${connectorId}\n${tool}` : "");

/** The calendar feed's setting: whose connected calendar to watch, how often, and whether it is on. */
export function CalendarSettings({ view }: { view: CrewView }) {
  const t = useT();
  const [feed, setFeed] = useState<CalendarFeed | null>(null);
  const [sources, setSources] = useState<CalendarSource[] | null>(null);
  const [problem, setProblem] = useState("");
  const load = useCallback(() => void meetingsApi.calendar().then(setFeed, (error) => setProblem(message(error))), []);
  useEffect(load, [load]);
  useCrewFeatureEvent("meetings", "calendar", load);
  const chat = feed?.chat ?? null;
  useEffect(() => {
    setSources(null);
    if (!chat) return;
    let current = true;
    void meetingsApi.calendarSources(chat).then((next) => { if (current) setSources(next); }, (error) => { if (current) { setSources([]); setProblem(message(error)); } });
    return () => { current = false; };
  }, [chatValue(chat)]);
  if (!feed) return problem ? <p role="alert" className="connector-problem">{problem}</p> : null;
  const save = (change: Parameters<typeof meetingsApi.setCalendar>[0]) => void meetingsApi.setCalendar(change).then((next) => { setFeed(next); setProblem(""); }, (error) => setProblem(message(error)));
  const chats = [...view.roster.bots.map((bot) => ({ value: `bot:${bot.id}`, label: bot.name })), ...view.roster.channels.map((channel) => ({ value: `channel:${channel.id}`, label: `#${channel.name}` }))];
  const name = chats.find((entry) => entry.value === chatValue(chat))?.label ?? "";
  const options = (sources ?? []).flatMap((source) => source.tools.map((tool) => ({ value: sourceValue(source.connectorId, tool), label: `${source.connectorName}: ${tool}`, source })));
  const ready = !!(feed.chat && feed.connectorId && feed.tool);
  const checked = feed.lastPolledAt ? t("notices.calendar.checked", { when: new Date(feed.lastPolledAt).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" }) }) : t("notices.calendar.never");
  return <>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
    <SettingsGroup>
      <SwitchRow title={t("notices.calendar.enable")} description={t("notices.calendar.enableHint")} checked={feed.enabled} disabled={!ready && !feed.enabled} onChange={(enabled) => save({ enabled })} />
      <SettingsRow title={t("notices.calendar.whose")}>
        <Select label={t("notices.calendar.whose")} value={chatValue(chat)} options={[{ value: "", label: t("notices.calendar.chooseBot") }, ...chats]}
          onChange={(value) => { const [kind, id] = value.split(":") as [CrewChat["kind"], string]; save({ chat: value ? { kind, id } : null, connectorId: "", connectorName: "", tool: "", enabled: false }); }} />
      </SettingsRow>
      {chat && <SettingsRow title={t("notices.calendar.source")} description={sources === null ? t("notices.calendar.loading") : !options.length ? t("notices.calendar.noSource", { name }) : undefined}>
        {options.length > 0 && <Select label={t("notices.calendar.source")} value={sourceValue(feed.connectorId, feed.tool)} options={[{ value: "", label: t("notices.calendar.chooseSource") }, ...options]}
          onChange={(value) => { const option = options.find((entry) => entry.value === value); save(option ? { connectorId: option.source.connectorId, connectorName: option.source.connectorName, tool: value.split("\n")[1] } : { connectorId: "", tool: "", enabled: false }); }} />}
      </SettingsRow>}
      <SettingsRow title={t("notices.calendar.every")} description={feed.problem ?? (feed.enabled ? checked : undefined)}>
        <Select label={t("notices.calendar.every")} value={String(feed.everyMinutes)} options={[5, 10, 15, 30].map((minutes) => ({ value: String(minutes), label: t("notices.calendar.minutes", { count: String(minutes) }) }))}
          onChange={(value) => save({ everyMinutes: Number(value) })} />
        <button type="button" className="button" disabled={!feed.enabled} onClick={() => void meetingsApi.checkCalendar().then(load, (error) => setProblem(message(error)))}>{t("notices.calendar.checkNow")}</button>
      </SettingsRow>
    </SettingsGroup>
  </>;
}

/** "Start notes for ...?" in the sidebar when a watched meeting starts: opens Meeting notes, records nothing itself. */
export function CalendarPrompt() {
  const t = useT();
  const [meeting, setMeeting] = useState<string | null>(null);
  useCrewFeatureEvent("meetings", "calendar-start", (payload) => setMeeting((payload as { title?: string }).title ?? null));
  if (!meeting) return null;
  return <div className="meetings-side-prompt" role="status">
    <span>{t("notices.calendar.title", { meeting })}</span>
    <span className="meetings-side-prompt-actions">
      <button type="button" className="button primary sm" onClick={() => { setMeeting(null); meetingsPage.open(); }}>{t("notices.calendar.open")}</button>
      <button type="button" className="button sm" onClick={() => setMeeting(null)}>{t("notices.calendar.dismiss")}</button>
    </span>
  </div>;
}
