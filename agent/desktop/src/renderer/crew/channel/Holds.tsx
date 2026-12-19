import { useCallback, useEffect, useState } from "react";
import type { CrewBot, CrewChannel, CrewHold } from "../../../shared.js";
import { Button } from "../../ui/index.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { currentLocale, useT } from "../locales/use-locale.js";

/** The channel's stopped members, kept current with the host's `crew-holds` events. */
export function useHolds(channel: CrewChannel | undefined): { holds: CrewHold[]; set(botId: string, held: boolean): void } {
  const shell = useCrewShell();
  const [holds, setHolds] = useState<CrewHold[]>([]);
  const load = useCallback(() => {
    if (!channel) { setHolds([]); return; }
    void window.desktop.crew.holds(channel.id).then(setHolds, () => setHolds([]));
  }, [channel?.id]);
  useEffect(() => {
    load();
    return window.desktop.onEvent((event) => { if (event.type === "crew-holds" && event.channelId === channel?.id) load(); });
  }, [load, channel?.id]);
  return { holds, set: (botId, held) => { if (channel) void shell.run(() => window.desktop.crew.hold(channel.id, botId, held)).then(load); } };
}

const names = (list: readonly CrewBot[]) => new Intl.ListFormat(currentLocale(), { type: "conjunction" }).format(list.map((bot) => bot.name));

/**
 * Above a channel's message box: who the user stopped, with Resume for each, and while the channel
 * works with more than one member, "Stop {name}" for each member that is not stopped.
 */
export function ChannelHolds({ channel }: { channel: CrewChannel }) {
  const t = useT();
  const view = useCrewView();
  const { holds, set } = useHolds(channel);
  const members = [channel.leadId, ...channel.memberIds].flatMap((id) => view.roster.bots.filter((bot) => bot.id === id));
  const held = members.filter((bot) => holds.some((hold) => hold.botId === bot.id));
  const working = view.activity({ kind: "channel", id: channel.id }).working;
  const free = members.filter((bot) => !held.includes(bot));
  // While a tool approval waits, the approval is the one thing above the message box.
  const reviewing = view.reviews.some((review) => review.conversationId === channel.conversationId);
  // Per-member stops are for rounds where several members answer; a lead's turn has the message box's one Stop.
  const stops = working && members.length > 1 && channel.responder !== "lead" && !reviewing;
  if (!held.length && !stops) return null;
  return <section className="crew-holds" aria-label={t("teams.holds.label")}>
    {held.length > 0 && <p className="crew-holds-line">
      <span>{t("teams.holds.line", { names: names(held) })}</span>
      {held.map((bot) => <Button key={bot.id} size="sm" variant="ghost" onClick={() => set(bot.id, false)}>{t("pause.resume", { name: bot.name })}</Button>)}
    </p>}
    {stops && <div className="crew-holds-stops">
      {free.map((bot) => <Button key={bot.id} size="sm" title={t("teams.holds.stopHint", { name: bot.name })} onClick={() => set(bot.id, true)}>{t("teams.holds.stop", { name: bot.name })}</Button>)}
    </div>}
  </section>;
}
