import type { CrewBot } from "../../../shared.js";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { placeOf } from "./ScreenTab.js";
import { factStarters } from "../../../home.js";
import { useHomeFacts } from "../../home-facts.js";
import { useState } from "react";
import { OptionCard } from "../chat/cards/index.js";
import { chatApi, problemText } from "../chat/useConversation.js";

interface Starter { id: string; title: string; line?: string; text: string }

/**
 * Ways to start, in an empty bot chat: each writes the start of a request into the message box and
 * focuses it. "Work on my computer" shows only where the bot has a computer. When the chat works in a
 * project folder, up to two starters from its local facts (uncommitted changes, tests, a README) come
 * first, the same ones the classic app's empty screen offers.
 */
export function ChatStarters({ bot, view }: { bot: CrewBot; view: CrewView }) {
  const t = useT();
  const [offerShown, setOfferShown] = useState(true);
  const facts = useHomeFacts(view.conversationId ? { conversationId: view.conversationId } : null);
  const where = facts?.project ? [facts.project.name, facts.project.branch].filter(Boolean).join(" \u00b7 ") : undefined;
  const fromFacts = (facts ? factStarters(facts, t) : []).flatMap((starter): Starter[] => "prompt" in starter ? [{ id: "", title: starter.label, line: where, text: starter.prompt }] : [])
    .slice(0, 2).map((starter, index) => ({ ...starter, id: `project-${index}` }));
  const general: Starter[] = [
    { id: "research", title: t("starters.research.title"), line: t("starters.research.line"), text: t("starters.research.text") },
    ...(placeOf(bot) !== "off" ? [{ id: "computer", title: t("starters.computer.title"), line: t("starters.computer.line"), text: t("starters.computer.text") }] : []),
    { id: "catch-up", title: t("starters.catchUp.title"), line: t("starters.catchUp.line"), text: t("starters.catchUp.text") },
    { id: "automate", title: t("starters.automate.title"), line: t("starters.automate.line"), text: t("starters.automate.text") },
  ];
  // Four cards: the project's own first, the computer one kept while the bot has a computer.
  const kept = general.filter((starter) => starter.id === "computer");
  const starters = [...fromFacts, ...general.filter((starter) => starter.id !== "computer")].slice(0, 4 - kept.length);
  starters.splice(Math.min(starters.length, fromFacts.length + 1), 0, ...kept);
  return <section className="chat-starters" aria-label={t("starters.label")}>
    <h2>{t("starters.label")}</h2>
    <div className="chat-starters-grid">
      {starters.map((starter) => <button key={starter.id} type="button" className="chat-starter" data-starter={starter.id} onClick={() => view.insert(starter.text)}>
        <strong>{starter.title}</strong>{starter.line && <span>{starter.line}</span>}
      </button>)}
    </div>
    {/* None of these: the person's own words start the conversation (the offer can be dismissed). */}
    {offerShown && view.selected && <OptionCard className="chat-starter-other" label={t("chatActions.startOffer")} options={[]} otherLabel={t("chatActions.somethingElse")}
      onPick={(text) => void chatApi.send(view.selected!, text, {}).catch((error) => view.report(problemText(error)))} onDismiss={() => setOfferShown(false)} />}
  </section>;
}
