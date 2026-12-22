/** Tools whose calls wait for the user through a card. */
export const WAITING_CARD_TOOLS = ["request_secret", "request_sign_in"] as const;
export type WaitingCardTool = (typeof WAITING_CARD_TOOLS)[number];
/** Every tool the cards part serves. */
export const CARD_TOOLS = [...WAITING_CARD_TOOLS, "suggest_connector", "show_notice", "update_my_profile"] as const;
export type CardTool = (typeof CARD_TOOLS)[number];

/** How long a waiting card stays open before the tool gives up. */
export const CARD_WAIT_MS = 15 * 60 * 1000;

/** A card whose tool call waits for the user. */
export interface PendingCard {
  id: string;
  conversationId: string;
  tool: WaitingCardTool;
  args: Record<string, unknown>;
  /** The bot that asked; a requested secret is kept for it alone. */
  botId?: string;
  createdAt: number;
  expiresAt: number;
  /** Set when the app restarted while the card waited: the tool call can no longer be answered. */
  endedAt?: number;
}

/** The first words of each tool result, so the card can show how it settled from the transcript alone. */
export const CARD_RESULTS = {
  saved: "Saved.",
  done: "Done.",
  declined: "The user declined.",
  expired: "No answer in time.",
  stopped: "Stopped before the user answered.",
  updated: "Updated.",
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

/** The part of a bot's profile the bot may change itself. */
export interface BotProfileFields { role: string; personality: string }

/** One change a bot made to its own profile (`update_my_profile`), kept so the card can show it and undo it after a restart. */
export interface ProfileChange {
  id: string;
  conversationId: string;
  botId: string;
  /** The fields as they were before the change (only the fields it changed). */
  before: Partial<BotProfileFields>;
  after: Partial<BotProfileFields>;
  at: number;
  undone: boolean;
}

/** The line of `update_my_profile`'s result that names its change: `Change: <id>`. */
export function profileChangeId(output: string): string | null {
  return /^Change: ([0-9a-f-]{36})$/m.exec(output)?.[1] ?? null;
}

/** How much a bot may do in one chat before it asks. */
/** `auto`: edits run, and a helper model reviews every other call, asking the person when it is unsure. */
export const APPROVAL_LEVELS = ["ask", "edits", "auto", "full"] as const;
export type ApprovalLevel = (typeof APPROVAL_LEVELS)[number];
export const APPROVAL_LEVEL_LABELS: Record<ApprovalLevel, string> = { ask: "Ask for approval", edits: "Auto-accept edits", auto: "Review for me", full: "Full access" };

/** A chat's approval settings. */
export interface ApprovalSettings {
  level: ApprovalLevel;
  /** Commands that run without asking: exactly as written, or starting with an entry that cannot chain another command. */
  allowlist: string[];
  /** The user confirmed Full access once; later choices of it need no confirm. */
  fullAccessConfirmed: boolean;
  /** In Crew, the bot whose settings these are: a bot's chats and threads use the bot's, a channel the answering bot's. */
  owner?: { id: string; name: string };
}
/** The most allowlist entries per chat or bot. */
export const ALLOWLIST_LIMIT = 100;
/** The longest allowlist entry. */
export const ALLOWLIST_ENTRY_LIMIT = 2000;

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
  /** Forgets a card that can no longer be answered (after Ask again). */
  forgetCard(cardId: string): Promise<void>;
  /** A profile change a bot made, by its change id; null when unknown. */
  profileChange(changeId: string): Promise<ProfileChange | null>;
  /** Restores the profile as it was before the change. */
  undoProfileChange(changeId: string): Promise<ProfileChange>;
  /** The approval settings of a conversation. */
  approvalSettings(conversationId: string): Promise<ApprovalSettings>;
  /** Sets how much the bot may do before it asks; Full access needs `confirmed` the first time. */
  setApprovalLevel(conversationId: string, level: ApprovalLevel, confirmed?: boolean): Promise<ApprovalSettings>;
  /** Replaces the command allowlist of a conversation. */
  setApprovalAllowlist(conversationId: string, prefixes: string[]): Promise<ApprovalSettings>;
  /** Saves a copy of a file of the conversation's folder where the user picks. The chosen path, or null on cancel. */
  saveFileCopy(conversationId: string, path: string): Promise<string | null>;
}
