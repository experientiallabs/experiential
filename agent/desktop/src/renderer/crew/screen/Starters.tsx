import type { CrewBot } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { placeOf } from "./ScreenTab.js";

interface Starter { id: string; title: string; line: string; text: string }

/**
 * Ways to start, in an empty bot chat: each writes the start of a request into the message box and
 * focuses it. "Work on my computer" shows only where the bot has a computer.
 */
export function ChatStarters({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const starters: Starter[] = [
    { id: "research", title: t("starters.research.title"), line: t("starters.research.line"), text: t("starters.research.text") },
    ...(placeOf(bot) !== "off" ? [{ id: "computer", title: t("starters.computer.title"), line: t("starters.computer.line"), text: t("starters.computer.text") }] : []),
    { id: "catch-up", title: t("starters.catchUp.title"), line: t("starters.catchUp.line"), text: t("starters.catchUp.text") },
    { id: "automate", title: t("starters.automate.title"), line: t("starters.automate.line"), text: t("starters.automate.text") },
  ];
  return <section className="chat-starters" aria-label={t("starters.label")}>
    <h2>{t("starters.label")}</h2>
    <div className="chat-starters-grid">
      {starters.map((starter) => <button key={starter.id} type="button" className="chat-starter" data-starter={starter.id} onClick={() => view.insert(starter.text)}>
        <strong>{starter.title}</strong><span>{starter.line}</span>
      </button>)}
    </div>
  </section>;
}
