import type { BoardCard } from "../../../../main/crew-features/board-model.js";
import { useT } from "../../locales/use-locale.js";
import { inboxSections } from "../../slots/inbox.js";
import type { CrewView } from "../../slots/types.js";
import { shortTime } from "../../shell.js";
import { openBoard, useBoardCards } from "./state.js";

/** Board cards that wait on the person: a card whose bot asked them something, and cards in Review. */
export function cardsForYou(cards: readonly BoardCard[]): { waiting: BoardCard[]; review: BoardCard[] } {
  return { waiting: cards.filter((card) => card.status === "waiting" && card.awaiting !== null), review: cards.filter((card) => card.status === "review") };
}

/** The Inbox's board section: Waiting on you and Review, each card opening on the board. Search narrows by title. */
function InboxCards({ view, query, close }: { view: CrewView; query: string; close(): void }) {
  const t = useT();
  const words = query.trim().toLowerCase();
  const { waiting, review } = cardsForYou((useBoardCards() ?? []).filter((card) => !words || card.title.toLowerCase().includes(words)));
  if (!waiting.length && !review.length) return null;
  const owner = (card: BoardCard) => view.roster.bots.find((bot) => bot.id === card.ownerId)?.name;
  const list = (label: string, cards: BoardCard[]) => cards.length > 0 && <section className="crew-inbox-section" aria-label={label}>
    <h3 className="crew-inbox-label">{label}</h3>
    <ul className="crew-inbox-list">{cards.map((card) => <li key={card.id} className="crew-inbox-convo">
      <button type="button" className="crew-inbox-convo-open" onClick={() => { close(); openBoard({ cardId: card.id }); }}>
        <span className="crew-inbox-convo-title">{card.title}{owner(card) && <span> · {owner(card)}</span>}</span>
        <span className="crew-inbox-time">{shortTime(card.updatedAt)}</span>
      </button>
    </li>)}</ul>
  </section>;
  return <>{list(t("roster.inbox.cardsWaiting"), waiting)}{list(t("roster.inbox.cardsReview"), review)}</>;
}

inboxSections.register({ id: "board-cards", order: 6, waitsOnYou: true, render: (props) => <InboxCards {...props} /> });
