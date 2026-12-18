import { useEffect, useState } from "react";
import { cardKey, type CardsApi, type PendingCard, type PendingCardsEvent } from "../../../../crew-chat-cards-types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { t } from "../../locales/use-locale.js";

/** The cards part's host actions (they join the `chat` feature). */
export const cardsApi = crewFeature<CardsApi>("chat");

/** The waiting cards of a conversation, kept current by the host's `cards-pending` event. */
export function usePendingCards(conversationId: string | null): PendingCard[] {
  const [cards, setCards] = useState<PendingCard[]>([]);
  useEffect(() => {
    setCards([]);
    if (!conversationId) return;
    let current = true;
    cardsApi.pendingCards(conversationId).then((list) => { if (current) setCards(list); }, () => {});
    return () => { current = false; };
  }, [conversationId]);
  useCrewFeatureEvent("chat", "cards-pending", (payload) => {
    const event = payload as PendingCardsEvent;
    if (event?.conversationId === conversationId && Array.isArray(event.cards)) setCards(event.cards);
  });
  return cards;
}

/** The waiting card a tool call in the transcript belongs to, if it still waits. */
export function pendingFor(cards: readonly PendingCard[], tool: string, args: Record<string, unknown>): PendingCard | undefined {
  const key = cardKey(tool, args);
  return cards.find((card) => cardKey(card.tool, card.args) === key);
}

/** Tool call ids the user dismissed in a conversation. */
export function useDismissed(conversationId: string | null): [Set<string>, (toolId: string) => void] {
  const [ids, setIds] = useState<Set<string>>(new Set());
  useEffect(() => {
    setIds(new Set());
    if (!conversationId) return;
    let current = true;
    cardsApi.dismissedCards(conversationId).then((list) => { if (current) setIds(new Set(list)); }, () => {});
    return () => { current = false; };
  }, [conversationId]);
  return [ids, (toolId) => {
    if (!conversationId) return;
    setIds((previous) => new Set([...previous, toolId]));
    void cardsApi.dismissCard(conversationId, toolId).catch(() => {});
  }];
}

/** "about 12 min" until a timestamp. */
export function minutesLeft(until: number, now = Date.now()): string {
  const minutes = Math.max(0, Math.ceil((until - now) / 60_000));
  return minutes <= 1 ? t("chatui.cards.underMinute") : t("chatui.cards.minutesLeft", { minutes });
}
