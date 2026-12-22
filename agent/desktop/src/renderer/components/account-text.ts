/**
 * The words of the sidebar's account footer (the account row, its usage card and the account menu), in
 * English. Both variants show the footer; a variant in another language passes its translations as the
 * `text` prop and its locale as `locale` (for the figures). `{name}` placeholders are filled by `fill`.
 */
export const englishAccountText = {
  account: "Account",
  creditBalance: "Credit balance",
  unavailable: "Unavailable",
  dailyPlanUsage: "Daily plan usage",
  tokensUsedToday: "{used} of {limit} tokens used today",
  creditsUsedToday: "{used} of {limit} credits used today",
  moreInfo: "More info",
  settings: "Settings",
  creditsAndPlan: "Credits and plan",
  switchAccount: "Switch account",
  cancelSignIn: "Cancel sign-in",
  signIn: "Sign in",
  refreshConnection: "Refresh connection",
  /** The full sentence: the status line's tooltip and the account menu's first line. */
  connected: "Connected to Experiential",
  /** The footer's own status word beside the dot; it never truncates mid-word. */
  connectedShort: "Connected",
  notConnected: "Not connected",
} as const;

export type AccountText = Record<keyof typeof englishAccountText, string>;

/** The footer's words: English, with whatever a variant translated laid over it. */
export function accountText(text?: Partial<AccountText>): AccountText {
  return text ? { ...englishAccountText, ...text } : englishAccountText;
}
