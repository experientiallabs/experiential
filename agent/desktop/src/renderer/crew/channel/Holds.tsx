import { useCallback, useEffect, useState } from "react";
import type { CrewBot, CrewChannel, CrewHold } from "../../../shared.js";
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
  if (!held.length && !(working && members.length > 1)) return null;
  return <section className="crew-holds" aria-label={t("teams.holds.label")}>
    {held.length > 0 && <p className="crew-holds-line">
      <span>{t("teams.holds.line", { names: names(held) })}</span>
      {held.map((bot) => <button key={bot.id} type="button" className="crew-holds-link" onClick={() => set(bot.id, false)}>{t("pause.resume", { name: bot.name })}</button>)}
    </p>}
    {working && members.length > 1 && <div className="crew-holds-stops">
      {free.map((bot) => <button key={bot.id} type="button" className="crew-holds-stop" title={t("teams.holds.stopHint", { name: bot.name })} onClick={() => set(bot.id, true)}>{t("teams.holds.stop", { name: bot.name })}</button>)}
    </div>}
  </section>;
}
