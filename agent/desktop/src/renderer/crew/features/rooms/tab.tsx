import { useEffect, useRef, useState } from "react";
import type { CrewChannel } from "../../../../shared.js";
import { MAX_TURNS_PER_MEMBER } from "../../../../crew-rooms.js";
import { BotAvatar } from "../../Avatar.js";
import { Button, ModelName, RadioGroup, Segmented, Select } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { saveResponder } from "./header.js";
import { channelMembers, responderOptions } from "./model.js";
import { openThread, reloadChannel, roomsApi, useRoomState } from "./store.js";
import { useT } from "../../locales/use-locale.js";

const limits = [10, 20, 30, 60, 120];
const problem = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

function Instructions({ channel, view }: { channel: CrewChannel; view: CrewView }) {
  const t = useT();
  const [draft, setDraft] = useState(channel.instructions);
  const [editing, setEditing] = useState(false);
  const field = useRef<HTMLTextAreaElement>(null);
  useEffect(() => { if (!editing) setDraft(channel.instructions); }, [channel.instructions, editing]);
  useEffect(() => { if (editing) field.current?.focus(); }, [editing]);
  async function save() {
    setEditing(false);
    if (draft.trim() === channel.instructions) return;
    try {
      await window.desktop.crew.saveChannel(channel.id, { name: channel.name, leadId: channel.leadId, memberIds: channel.memberIds, instructions: draft, folder: channel.folder, responder: channel.responder });
      await view.refresh();
    } catch (error) { view.report(problem(error)); setDraft(channel.instructions); }
  }
  return <section aria-label={t("crew.profile.instructions")}>
    <div className="flex items-center"><h3>{t("crew.profile.instructions")}</h3>{!editing && <button className="skill-manage ms-auto" onClick={() => setEditing(true)}>{t("common.edit")}</button>}</div>
    {editing
      ? <div className="crew-field"><textarea ref={field} rows={6} value={draft} aria-label={t("teams.room.instructionsLabel")} placeholder={t("teams.room.instructionsPlaceholder")}
        onChange={(event) => setDraft(event.target.value)} onBlur={() => void save()}
        onKeyDown={(event) => {
          if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); void save(); }
          if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setDraft(channel.instructions); setEditing(false); }
        }} /><span className="crew-field-hint">{t("teams.room.instructionsHint")}</span></div>
      : <button className="crew-room-instructions" onClick={() => setEditing(true)}>{channel.instructions || <span className="text-muted">{t("teams.room.instructionsEmpty")}</span>}</button>}
  </section>;
}

/** The Room tab of a channel's profile: who answers, turns, time limit, members, instructions, folder. */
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
  return <>
    <section aria-label={t("teams.rooms.whoResponds")}>
      <h3>{t("teams.rooms.whoResponds")}</h3>
      <RadioGroup label={t("teams.rooms.whoResponds")} className="crew-room-radios" value={channel.responder}
        options={responderOptions.map((option) => ({ value: option.value, label: option.label(lead?.name ?? t("teams.room.theLead")), description: option.hint }))}
        onChange={(value) => void saveResponder(view, channel, value)} />
      {channel.responder === "auto" && room?.routingProblem && <p className="crew-room-hint mt-2">{room.routingProblem}</p>}
    </section>
    <section aria-label={t("teams.room.turns")}>
      <h3>{t("teams.room.turns")}</h3>
      <Segmented label={t("teams.room.turns")} value={String(room?.settings.turns ?? 1)} onChange={(value) => { if (room) configure({ turns: Number(value) }); }}
        options={Array.from({ length: MAX_TURNS_PER_MEMBER }, (_, index) => ({ value: String(index + 1), label: String(index + 1), disabled: !room }))} />
    </section>
    <section aria-label={t("teams.room.timeLimit")}>
      <h3>{t("teams.room.timeLimit")}</h3>
      <Select label={t("teams.room.timeLimit")} value={String(timeout)} disabled={!room} options={limitOptions} onChange={(value) => configure({ timeoutMinutes: Number(value) })} />
    </section>
    <section aria-label={t("crew.profile.members")}>
      <h3>{t("crew.profile.members")}</h3>
      {members.map((bot) => <div key={bot.id} className="crew-room-member" data-held={held.has(bot.id) ? "" : undefined}>
        <BotAvatar bot={bot} size={32} />
        <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{bot.name}{bot.id === channel.leadId && <span className="ms-1.5 text-xs font-normal text-muted">{t("crew.profile.lead")}</span>}</span>
          <span className="block truncate text-xs text-muted">{held.has(bot.id) ? t("teams.room.held") : bot.role || <ModelName id={bot.model} />}</span></span>
        <Button size="sm" variant="ghost" disabled={!room} aria-label={held.has(bot.id) ? t("pause.resume", { name: bot.name }) : t("teams.room.holdNamed", { name: bot.name })} onClick={() => hold(bot.id, !held.has(bot.id))}>{held.has(bot.id) ? t("teams.room.resume") : t("teams.room.hold")}</Button>
      </div>)}
    </section>
    <Instructions channel={channel} view={view} />
    <section aria-label={t("teams.room.folder")}>
      <h3>{t("teams.room.folder")}</h3>
      <p className="truncate text-xs" title={channel.folder.kind === "project" ? channel.folder.path : undefined}>{channel.folder.kind === "project" ? channel.folder.path.replace(/^\/Users\/[^/]+/, "~") : t("teams.room.ownFolder")}</p>
    </section>
  </>;
}
