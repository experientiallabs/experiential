// Navigation: Back and Forward through the session (Mod+[ and Mod+]), Recent conversations in the sidebar, and a bot's unfinished jobs.
import { t } from "../../locales/use-locale.js";
import { overlays } from "../../slots/overlays.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { sidebarSections } from "../../slots/sidebar.js";
import { caps, ctrlTab, mod, registerCrewShortcut, type ShortcutRun } from "../../palette/shortcuts.js";
import { goBack, goForward } from "./history.js";
import { HistoryRecorder, RecentConversations, SidebarSetting, UnfinishedJobs } from "./parts.js";
import { settingsSections } from "../../slots/settings.js";

overlays.register({ id: "navigation-history", order: 0, render: (view) => <HistoryRecorder key="navigation-history" view={view} /> });
sidebarSections.register({ id: "recent-conversations", order: 5, render: (view) => <RecentConversations key="recent-conversations" view={view} /> });
// Named like the panel's own Activity tab, so it is drawn inside it.
profileTabs.register({ id: "unfinished-jobs", order: 1, get label() { return t("shellui.panel.tab.activity"); }, appliesTo: ["bot"], place: "panel",
  render: ({ bot }) => bot ? <UnfinishedJobs key={bot.id} bot={bot} /> : null });

const bracket = (key: string, code: string) => (event: { key: string; code?: string }) => event.key === key || event.code === code;
registerCrewShortcut({ id: "history-back", group: "Navigation", label: "nav.shortcutBack", keys: caps(["Mod", "["]),
  matches: (event, mac) => mod(event, mac, false) && bracket("[", "BracketLeft")(event), run: ({ view }) => goBack(view.select) || true });
registerCrewShortcut({ id: "history-forward", group: "Navigation", label: "nav.shortcutForward", keys: caps(["Mod", "]"]),
  matches: (event, mac) => mod(event, mac, false) && bracket("]", "BracketRight")(event), run: ({ view }) => goForward(view.select) || true });

/** Ctrl+Tab steps through the open bot's conversations (its main one, then its threads); other chats keep Mod+Shift+[ and ]. */
function stepThread({ view }: ShortcutRun, direction: 1 | -1): boolean {
  const bot = view.selected?.kind === "bot" ? view.bot : undefined;
  if (!bot) return false;
  const ids = [bot.conversationId, ...bot.threads.filter((id) => !view.state.conversations.find((entry) => entry.id === id)?.archived)];
  if (ids.length < 2) return true;
  const at = Math.max(0, ids.indexOf(view.selected?.thread ?? bot.conversationId));
  const next = ids[(at + direction + ids.length) % ids.length]!;
  view.select(next === bot.conversationId ? { kind: "bot", id: bot.id } : { kind: "bot", id: bot.id, thread: next });
  return true;
}
registerCrewShortcut({ id: "next-thread", group: "Navigation", label: "nav.shortcutNextThread", keys: caps(["Ctrl", "Tab"]),
  matches: (event) => ctrlTab(event, false), run: (context) => stepThread(context, 1) });
registerCrewShortcut({ id: "previous-thread", group: "Navigation", label: "nav.shortcutPreviousThread", keys: caps(["Ctrl", "Shift", "Tab"]),
  matches: (event) => ctrlTab(event, true), run: (context) => stepThread(context, -1) });

settingsSections.register({ id: "sidebar", order: 14, get label() { return t("nav.sidebar"); }, rows: () => [t("nav.sidebar")], render: () => <SidebarSetting /> });
