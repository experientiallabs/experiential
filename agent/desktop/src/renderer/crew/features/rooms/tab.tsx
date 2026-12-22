import { MoreHorizontal } from "lucide-react";
import type { CrewBot, CrewChannel } from "../../../../shared.js";
import { MAX_DESCRIPTION, MAX_TURNS_PER_MEMBER } from "../../../../crew-rooms.js";
import { useState } from "react";
import { BotAvatar } from "../../Avatar.js";
import { IconButton, Menu, ModelName, Select, SettingsRow, SettingsSection, useMenu } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { saveResponder } from "./header.js";
import { channelMembers, description, responderOptions } from "./model.js";
import { openThread, reloadChannel, roomsApi, useRoomState } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const limits = [10, 20, 30, 60, 120];
const problem = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** A channel's Room settings: its lead, who answers, how many turns and how long each runs, and the members (hold one from its menu). */
export function RoomTab({ channel, view }: { channel: CrewChannel; view: CrewView }) {
  const t = useT();
  const room = useRoomState(channel.id, openThread(view));
  const members = channelMembers(channel, view.roster.bots);
  const lead = members.find((bot) => bot.id === channel.leadId);
  const held = new Set(room?.settings.holds ?? []);
  const configure = (settings: { turns?: number; timeoutMinutes?: number }) =>
    void roomsApi.configure(channel.id, settings).then(() => reloadChannel(channel.id), (error) => view.report(problem(error)));
  const hold = (botId: string, on: boolean) =>
    void roomsApi.hold(channel.id, botId, on).then(() => reloadChannel(channel.id), (error) => view.report(problem(error)));
  const timeout = room?.settings.timeoutMinutes ?? 20;
  const limitOptions = [...new Set([...limits, timeout])].sort((a, b) => a - b)
    .map((minutes) => ({ value: String(minutes), label: minutes < 60 ? t("teams.turns.minutes", { count: minutes }) : t("teams.room.hours", { count: minutes / 60 }) }));
  const chosen = responderOptions.find((option) => option.value === channel.responder);
  return <SettingsSection>
    <SettingsRow stack title={t("teams.room.description")} description={t("teams.room.descriptionHint")}>
      <DescriptionField key={description(channel)} channel={channel} view={view} />
    </SettingsRow>
    {members.length > 1 && <SettingsRow title={t("crew.profile.lead")}>
      <Select label={t("crew.profile.lead")} value={channel.leadId} options={members.map((bot) => ({ value: bot.id, label: bot.name }))}
        onChange={(leadId) => void saveResponder(view, channel, channel.responder, leadId)} />
    </SettingsRow>}
    {/* One row like the others (S6): the choice in a field whose menu explains each; one muted line explains the chosen one. */}
    <SettingsRow title={t("teams.rooms.whoResponds")}
      description={channel.responder === "auto" && room?.routingProblem ? room.routingProblem : chosen?.hint}>
      <Select label={t("teams.rooms.whoResponds")} value={channel.responder}
        options={responderOptions.map((option) => ({ value: option.value, label: option.label(lead?.name ?? t("teams.room.theLead")), hint: option.hint }))}
        onChange={(value) => void saveResponder(view, channel, value)} />
    </SettingsRow>
    <SettingsRow title={t("teams.room.turns")}>
      <Select label={t("teams.room.turns")} value={String(room?.settings.turns ?? 1)} disabled={!room} onChange={(value) => configure({ turns: Number(value) })}
        options={Array.from({ length: MAX_TURNS_PER_MEMBER }, (_, index) => ({ value: String(index + 1), label: String(index + 1) }))} />
    </SettingsRow>
    <SettingsRow title={t("teams.room.timeLimit")}>
      <Select label={t("teams.room.timeLimit")} value={String(timeout)} disabled={!room} options={limitOptions} onChange={(value) => configure({ timeoutMinutes: Number(value) })} />
    </SettingsRow>
    <SettingsRow stack title={t("crew.profile.members")}>
      <ul className="crew-room-members" aria-label={t("crew.profile.members")}>
        {members.map((bot) => <MemberRow key={bot.id} bot={bot} isLead={bot.id === channel.leadId} held={held.has(bot.id)} disabled={!room} hold={(on) => hold(bot.id, on)} />)}
      </ul>
    </SettingsRow>
  </SettingsSection>;
}

/** One member: avatar, name and role (or "Held"), and a menu with Hold or Resume. */
function MemberRow({ bot, isLead, held, disabled, hold }: { bot: CrewBot; isLead: boolean; held: boolean; disabled: boolean; hold(on: boolean): void }) {
  const t = useT();
  const menu = useMenu();
  return <li className="crew-room-member" data-held={held ? "" : undefined}>
    <BotAvatar bot={bot} size={24} />
    <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{bot.name}{isLead && <span className="ms-1.5 text-xs font-normal text-muted">{t("crew.profile.lead")}</span>}</span>
      <span className="block truncate text-xs text-muted">{held ? t("teams.room.held") : bot.role || <ModelName id={bot.model} />}</span></span>
    <IconButton label={t("crew.sidebar.actions", { name: bot.name })} icon={<MoreHorizontal size={14} />} size={24} disabled={disabled}
      aria-haspopup="menu" aria-expanded={!!menu.anchor} onClick={(event) => menu.toggle(event.currentTarget)} />
    {menu.anchor && <Menu label={t("crew.sidebar.actions", { name: bot.name })} anchor={menu.anchor} align="end" close={menu.close}
      entries={[{ id: "hold", label: held ? t("pause.resume", { name: bot.name }) : t("teams.room.holdNamed", { name: bot.name }), run: () => hold(!held) }]} />}
  </li>;
}

/** The channel's one line under its name: saved when the field loses focus or on Enter; Escape puts the saved text back. */
function DescriptionField({ channel, view }: { channel: CrewChannel; view: CrewView }) {
  const t = useT();
  const saved = description(channel);
  const [value, setValue] = useState(saved);
  const save = () => {
    if (value.trim() === saved) return;
    void roomsApi.configure(channel.id, { description: value }).then(() => view.refresh(), (error) => { setValue(saved); view.report(problem(error)); });
  };
  return <input className="crew-room-description-input" aria-label={t("teams.room.description")} placeholder={t("teams.room.descriptionPlaceholder")} maxLength={MAX_DESCRIPTION} value={value}
    onChange={(event) => setValue(event.target.value)} onBlur={save}
    onKeyDown={(event) => { if (event.key === "Enter") event.currentTarget.blur(); if (event.key === "Escape") { setValue(saved); event.stopPropagation(); } }} />;
}
