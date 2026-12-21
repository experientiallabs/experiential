import { createContext, useContext } from "react";

/**
 * The words of the settings sheet's own sections (General, Account, Skills, About, the Connectors
 * chrome), in English. A variant that shows another language passes its translations through
 * `SettingsWords.text`; any word it leaves out stays English. `{name}` placeholders are filled by `fill`.
 */
export const englishSheetText = {
  close: "Close settings",
  sectionList: "Settings sections",
  appearance: "Appearance",
  appearanceHint: "Follow your system, or always use light or dark.",
  appearanceSystem: "System",
  appearanceLight: "Light",
  appearanceDark: "Dark",
  appearanceReadProblem: "Could not read the saved appearance.",
  appearanceSaveProblem: "Could not save the appearance. Try again.",
  chrome: "Chrome",
  browserAccess: "Browser access",
  browserAccessHint: "Give each chat a shared, colored tab group in your regular Chrome window.",
  browserAccessSetup: "Install the Playwright Extension in the Chrome profile you use. When a chat connects, pick its tabs in Chrome. Drag tabs into or out of the group to change what you share.",
  browserExtension: "Get the Chrome extension",
  browserReadProblem: "Could not read the browser setting.",
  browserSaveProblem: "Could not save the browser setting. Try again.",
  browserStoreProblem: "Could not open the Chrome Web Store.",
  keyboard: "Keyboard",
  openSettings: "Open settings",
  account: "Account",
  workspace: "Workspace",
  signedInAs: "Signed in as",
  notSignedIn: "Not signed in",
  connectedAccount: "Connected account",
  cancelSignIn: "Cancel sign-in",
  switchAccount: "Switch account",
  signIn: "Sign in",
  connection: "Connection",
  remoteGateway: "Remote gateway",
  remoteGatewayHint: "Models run through the Experiential gateway. Local files and commands stay on this computer.",
  connected: "Connected",
  offline: "Offline",
  signInToConnect: "Sign in to connect",
  refreshConnection: "Refresh connection",
  planAndCredits: "Plan and credits",
  creditBalance: "Credit balance",
  creditBalanceHint: "Credits pay for model usage. Buy credits or change your plan on the Experiential website.",
  credits: "{amount} credits",
  unavailable: "Unavailable",
  signInToView: "Sign in to view",
  creditsAndPlan: "Credits and plan",
  openWebsite: "Open website",
  skillLibrary: "Skill library",
  skillLibraryHint: "Skills are reusable instructions you can run from the Skills tab beside any chat. Skills saved for all chats appear here with the built-in ones.",
  manageSkills: "Manage skills",
  skills: "Skills",
  scopeChat: "This chat",
  scopeApp: "All chats",
  scopeBuiltin: "Built-in",
  version: "Version",
  versionLine: "Version {version}",
  readingVersion: "Reading version...",
  versionProblem: "Could not read the app version.",
  details: "Details",
  platform: "Platform",
  legal: "Legal",
  notices: "Open-source notices",
  noticesHint: "Exp Desktop is licensed under Apache 2.0 and includes open-source software under their own licenses.",
  viewNotices: "View notices",
  connectorsLede: "New chats can use connected apps. Each chat asks before a tool's first use.",
  connectorsSignIn: "Sign in to Exp Desktop to connect your accounts.",
  connectorsConnected: "Connected",
  browseConnectors: "Browse connectors",
  searchConnectors: "Search connectors",
  filterCategory: "Filter by category",
  allCategories: "All",
  noConnectorMatch: "No connectors match \"{query}\". You can add any MCP server under Your MCP servers.",
  allConnected: "Every connector in this category is connected.",
} as const;

export type SheetText = Record<keyof typeof englishSheetText, string>;

export const SheetTextContext = createContext<SheetText>(englishSheetText);

/** The sheet's words in the window's language (English unless a variant provides them). */
export function useSheetText(): SheetText { return useContext(SheetTextContext); }

/** Fills `{name}` placeholders. */
export function fill(text: string, values: Record<string, string | number>): string {
  return text.replace(/\{(\w+)\}/g, (whole, name: string) => (name in values ? String(values[name]) : whole));
}
