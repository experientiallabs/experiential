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

/** A channel's Room settings: its lead, who answers, turns, the time limit and which members are held. */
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
    {members.length > 1 && <section aria-label={t("crew.profile.lead")}>
      <h3>{t("crew.profile.lead")}</h3>
      <Select label={t("crew.profile.lead")} value={channel.leadId} options={members.map((bot) => ({ value: bot.id, label: bot.name }))}
        onChange={(leadId) => void saveResponder(view, channel, channel.responder, leadId)} />
    </section>}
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
  </>;
}
