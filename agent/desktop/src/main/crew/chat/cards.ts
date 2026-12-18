import type { ChatPart } from "./parts.js";

/** What the cards part needs from the app. */
export interface CardDeps { openSettings(section?: string): void }

/** Cards bots raise in the transcript and their tools (`CardsApi` in crew-chat-cards-types.ts). */
export function cardsPart(_deps: CardDeps): ChatPart {
  return { handlers: {} };
}
