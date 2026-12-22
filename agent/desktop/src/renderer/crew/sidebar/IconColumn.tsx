import { House, Search } from "lucide-react";
import type { CrewChat } from "../../../shared.js";
import { BotAvatar, ChannelAvatar, avatarState } from "../Avatar.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { useT } from "../locales/use-locale.js";

const same = (a: CrewChat | null, b: CrewChat) => !!a && a.kind === b.kind && a.id === b.id;

/**
 * The sidebar as a column of icons (Cmd/Ctrl+\, Home on its divider, or dragged narrow): search, Home,
 * then each bot's face and each channel, named in their tooltips. Search opens the command palette.
 */
export function IconColumn() {
  const t = useT();
  const view = useCrewView();
  const shell = useCrewShell();
  const bots = view.roster.bots.filter((bot) => bot.archivedAt === null && !bot.hidden);
  return <nav className="crew-icons" aria-label="Crew">
    <button type="button" className="crew-icons-button" aria-label={t("shellui.common.search")} title={t("shellui.common.search")} onClick={shell.openPalette}><Search size={16} /></button>
    <button type="button" className="crew-icons-button" aria-label={t("shellui.home.label")} title={t("shellui.home.label")} aria-current={!view.selected ? "page" : undefined}
      onClick={() => view.select(null)}><House size={16} /></button>
    <span className="crew-icons-rule" aria-hidden="true" />
    {bots.map((bot) => {
      const chat: CrewChat = { kind: "bot", id: bot.id };
      return <button key={bot.id} type="button" className="crew-icons-button" aria-label={bot.name} title={bot.name} aria-current={same(view.selected, chat) ? "page" : undefined}
        onClick={() => view.select(chat)}><BotAvatar bot={bot} size={32} state={bot.paused ? undefined : avatarState(view.activity(chat))} /></button>;
    })}
    {view.roster.channels.length > 0 && <span className="crew-icons-rule" aria-hidden="true" />}
    {view.roster.channels.map((channel) => {
      const chat: CrewChat = { kind: "channel", id: channel.id };
      return <button key={channel.id} type="button" className="crew-icons-button" aria-label={channel.name} title={channel.name} aria-current={same(view.selected, chat) ? "page" : undefined}
        onClick={() => view.select(chat)}><ChannelAvatar size={32} /></button>;
    })}
  </nav>;
}
