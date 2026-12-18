import type { CrewBot, CrewChat } from "../../../../shared.js";
import { isStarterSet, STARTER_ASKS, STARTERS_FEATURE, type StartersExtension } from "../../../../crew-starters.js";
import { sameChat, useCrewShell } from "../../shell.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { extensionOf } from "../../view.js";

/**
 * N-1020: example asks for a ready-made bot that carries them (the general helper). A tap sends
 * the ask in the bot's open conversation (its main one when none of its threads is open).
 */
export function TryAskingCard({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const shell = useCrewShell();
  const set = extensionOf<StartersExtension>(bot, STARTERS_FEATURE)?.set;
  if (!isStarterSet(set)) return null;
  const open = view.selected?.kind === "bot" && view.selected.id === bot.id ? view.selected : null;
  const chat: CrewChat = open ?? { kind: "bot", id: bot.id };
  const asks = Array.from({ length: STARTER_ASKS }, (_unused, index) => t(`rosterCross.ask.${set}.${index + 1}`));
  return <section aria-label={t("rosterCross.tryAsking")}>
    <h3>{t("rosterCross.tryAsking")}</h3>
    <ul className="crew-bp-list">{asks.map((ask) => <li key={ask}>
      <button type="button" className="crew-bp-row" onClick={() => void shell.run(async () => {
        await window.desktop.crew.send(chat, ask);
        if (!sameChat(view.selected, chat)) view.select(chat);
        await view.refresh();
      })}><span className="crew-bp-row-title">{ask}</span></button>
    </li>)}</ul>
  </section>;
}
