import { BrowserTab } from "../browser/BrowserTab.js";
import { BrowserSettings } from "../browser/BrowserSettings.js";
import { BrowserOverlayHost } from "../browser/Overlays.js";
import { t } from "../locales/use-locale.js";
import { BROWSER_TOOLS, StepStrip } from "../browser/StepStrip.js";
import "../browser/picks.js";
import { messageRenderers, toolRenderer } from "../slots/messages.js";
import { overlays } from "../slots/overlays.js";
import { composerBanners } from "../slots/composer.js";
import { BrowserDock } from "../browser/Dock.js";
import { profileTabs } from "../slots/profile-tabs.js";
import { usePanelTarget } from "../browser/state.js";
import { settingsSections } from "../slots/settings.js";

// Each bot's built-in browser: a live panel in its profile, its steps in the transcript, and Settings → Browser.
profileTabs.register({ id: "browser", get label() { return t("voice.features.browser"); }, appliesTo: ["bot"], order: 41, place: "settings",
  // A live panel tab while the bot has its browser; its settings section otherwise.
  usePanel: ({ bot, view }) => usePanelTarget(bot?.id ?? "", view.roster).target?.enabled === true, render: ({ bot, view }) => bot ? <BrowserTab key={bot.id} bot={bot} view={view} /> : null });
for (const tool of BROWSER_TOOLS) {
  messageRenderers.register(toolRenderer({ id: `bot-browser-${tool.replaceAll("_", "-")}`, tool,
    render: ({ toolId, turn, running, view }) => <StepStrip toolId={toolId} turn={turn} running={running} conversationId={view.conversationId} /> }));
}
// The browser's requests (hand over, the page's questions) dock above the message box with the approvals.
composerBanners.register({ id: "bot-browser-dock", order: 6, render: ({ view }) => <BrowserDock view={view} /> });
overlays.register({ id: "bot-browser", render: () => <BrowserOverlayHost /> });
settingsSections.register({ id: "bot-browser", get label() { return t("voice.features.browser"); }, order: 41, render: () => <BrowserSettings /> });
