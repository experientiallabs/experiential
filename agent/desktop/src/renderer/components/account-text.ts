/**
 * The words of the sidebar's account footer (the usage panel, its hover card and the account menu), in
 * English. Both variants show the footer; a variant in another language passes its translations as the
 * `text` prop and its locale as `locale` (for the figures). `{name}` placeholders are filled by `fill`.
 */
export const englishAccountText = {
  account: "Account",
  accountUsage: "Account usage",
  credits: "Credits",
  creditBalance: "Credit balance",
  unavailable: "Unavailable",
  loading: "Loading…",
  dailyPlanUsage: "Daily plan usage",
  noSharedLimit: "No shared daily limit",
  view: "View",
  viewModelLimit: "View model limit",
  viewAllLimits: "View all daily limits ({count})",
  tokensUsedToday: "{used} of {limit} tokens used today",
  creditsUsedToday: "{used} of {limit} credits used today",
  percentUsed: "{figure} used.",
  moreInfo: "More info",
  opensCredits: "Opens the platform Credits page in your browser",
  settings: "Settings",
  creditsAndPlan: "Credits and plan",
  switchAccount: "Switch account",
  cancelSignIn: "Cancel sign-in",
  signIn: "Sign in",
  refreshConnection: "Refresh connection",
  /** The full sentence: the status line's tooltip and the account menu's first line. */
  connected: "Remote gateway connected",
  /** The footer's own status word beside the dot; it never truncates mid-word. */
  connectedShort: "Connected",
  notConnected: "Not connected",
} as const;

export type AccountText = Record<keyof typeof englishAccountText, string>;

/** The footer's words: English, with whatever a variant translated laid over it. */
export function accountText(text?: Partial<AccountText>): AccountText {
  return text ? { ...englishAccountText, ...text } : englishAccountText;
}
