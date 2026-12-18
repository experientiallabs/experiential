import { BrowserTab } from "../browser/BrowserTab.js";
import { BrowserSettings } from "../browser/BrowserSettings.js";
import { BrowserOverlayHost } from "../browser/Overlays.js";
import { t } from "../locales/use-locale.js";
import { BROWSER_TOOLS, StepStrip } from "../browser/StepStrip.js";
import "../browser/picks.js";
import { messageRenderers, toolRenderer } from "../slots/messages.js";
import { overlays } from "../slots/overlays.js";
import { profileTabs } from "../slots/profile-tabs.js";
import { settingsSections } from "../slots/settings.js";

// Each bot's built-in browser: a live panel in its profile, its steps in the transcript, and Settings → Browser.
profileTabs.register({ id: "browser", get label() { return t("voice.features.browser"); }, appliesTo: ["bot"], order: 41, render: ({ bot, view }) => bot ? <BrowserTab key={bot.id} bot={bot} view={view} /> : null });
for (const tool of BROWSER_TOOLS) {
  messageRenderers.register(toolRenderer({ id: `bot-browser-${tool.replaceAll("_", "-")}`, tool,
    render: ({ toolId, turn, running, view }) => <StepStrip toolId={toolId} turn={turn} running={running} conversationId={view.conversationId} /> }));
}
overlays.register({ id: "bot-browser", render: () => <BrowserOverlayHost /> });
settingsSections.register({ id: "bot-browser", get label() { return t("voice.features.browser"); }, order: 41, render: () => <BrowserSettings /> });
