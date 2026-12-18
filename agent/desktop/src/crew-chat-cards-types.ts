/** Tools whose calls wait for the user through a card. */
export const WAITING_CARD_TOOLS = ["request_secret", "request_sign_in"] as const;
export type WaitingCardTool = (typeof WAITING_CARD_TOOLS)[number];
/** Every tool the cards part serves. */
export const CARD_TOOLS = [...WAITING_CARD_TOOLS, "suggest_connector", "show_notice"] as const;
export type CardTool = (typeof CARD_TOOLS)[number];

/** How long a waiting card stays open before the tool gives up. */
export const CARD_WAIT_MS = 15 * 60 * 1000;
/** Where saved secrets live, relative to the conversation's working folder. */
export const SECRETS_FOLDER = ".secrets";

/** A card whose tool call waits for the user. */
export interface PendingCard {
  id: string;
  conversationId: string;
  tool: WaitingCardTool;
  args: Record<string, unknown>;
  createdAt: number;
  expiresAt: number;
}

/** The first words of each tool result, so the card can show how it settled from the transcript alone. */
export const CARD_RESULTS = {
  saved: "Saved.",
  done: "Done.",
  declined: "The user declined.",
  expired: "No answer in time.",
  stopped: "Stopped before the user answered.",
} as const;
export type CardOutcome = keyof typeof CARD_RESULTS;

/** How a finished card tool call settled, read from its output. */
export function cardOutcome(output: string, error: boolean): CardOutcome | null {
  if (error) return output.startsWith(CARD_RESULTS.stopped) ? "stopped" : null;
  for (const [outcome, prefix] of Object.entries(CARD_RESULTS) as [CardOutcome, string][]) if (output.startsWith(prefix)) return outcome;
  return null;
}

/** The order-insensitive key that ties a tool call in the transcript to its waiting card. */
export function cardKey(tool: string, args: Record<string, unknown>): string {
  const sorted = (value: unknown): unknown => Array.isArray(value) ? value.map(sorted)
    : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([key, item]) => [key, sorted(item)]))
    : value;
  return `${tool}:${JSON.stringify(sorted(args))}`;
}

/** The `cards-pending` event: the waiting cards of one conversation after a change. */
export interface PendingCardsEvent { conversationId: string; cards: PendingCard[] }

/** The cards part of the `chat` feature (main/crew/chat/cards.ts). */
export interface CardsApi {
  /** Waiting cards of a conversation, oldest first. */
  pendingCards(conversationId: string): Promise<PendingCard[]>;
  /** Saves the secret a `request_secret` card asked for. */
  saveSecret(cardId: string, value: string): Promise<void>;
  /** Finishes a `request_sign_in` card; `note` goes back to the bot. */
  signedIn(cardId: string, note?: string): Promise<void>;
  /** "Not now" or Cancel on a waiting card. */
  declineCard(cardId: string): Promise<void>;
  /** Hides a card that does not wait (connector suggestion, notice). */
  dismissCard(conversationId: string, toolId: string): Promise<void>;
  /** Tool call ids of dismissed cards in a conversation. */
  dismissedCards(conversationId: string): Promise<string[]>;
  /** Opens an https link in the browser. */
  openCardLink(url: string): Promise<void>;
  /** Opens Settings at Connectors. */
  openConnectors(): Promise<void>;
  /** Saves a copy of a file of the conversation's folder where the user picks. The chosen path, or null on cancel. */
  saveFileCopy(conversationId: string, path: string): Promise<string | null>;
}
