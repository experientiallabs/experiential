import { t } from "../locale/use-locale.js";

/**
 * The words of the sidebar's account footer (the account row, its usage card and the account menu).
 * `{name}` placeholders are filled by `fill`.
 */
/** The English words, which name the keys (`shellui.account.<name>`) of every translation. */
const englishAccountText = {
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
  connected: "Remote gateway connected",
  /** The footer's own status word beside the dot; it never truncates mid-word. */
  connectedShort: "Connected",
  notConnected: "Not connected",
} as const;

export type AccountText = Record<keyof typeof englishAccountText, string>;

/** The footer's words in the window's language. */
export function accountText(): AccountText {
  return Object.fromEntries(Object.keys(englishAccountText).map((key) => [key, t(`shellui.account.${key}`)])) as AccountText;
}
