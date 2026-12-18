import { Crosshair } from "lucide-react";
import { BrowserTab } from "../browser/BrowserTab.js";
import { ComputerSettings } from "../screen/ComputerSettings.js";
import { COMPUTER_TOOLS, FrameStrip } from "../screen/FrameStrip.js";
import { ControlBar, ScreenOverlayHost } from "../screen/Overlays.js";
import { ScreenHeader } from "../screen/ScreenHeader.js";
import { placeOf, ScreenTab } from "../screen/ScreenTab.js";
import { screenOverlay, useComputer } from "../screen/state.js";
import { chatMenuItems } from "../slots/chat-menu.js";
import { composerAccessories } from "../slots/composer.js";
import { headerActions } from "../slots/header.js";
import { messageRenderers, toolRenderer } from "../slots/messages.js";
import { overlays } from "../slots/overlays.js";
import { profileTabs } from "../slots/profile-tabs.js";
import { settingsSections } from "../slots/settings.js";
import type { CrewView } from "../slots/types.js";

// Local computer use: this Mac's screen, a private sandbox per bot, and the bot's browser.
profileTabs.register({ id: "screen", label: "Screen", appliesTo: ["bot"], order: 40, render: ({ bot, view }) => bot ? <ScreenTab key={bot.id} bot={bot} report={view.report} /> : null });
profileTabs.register({ id: "browser", label: "Browser", appliesTo: ["bot"], order: 41, render: ({ bot, view }) => bot ? <BrowserTab key={bot.id} bot={bot} view={view} /> : null });
for (const tool of COMPUTER_TOOLS) {
  messageRenderers.register(toolRenderer({ id: `computer-${tool.replaceAll("_", "-")}`, tool,
    render: ({ toolId, turn, running, view }) => <FrameStrip toolId={toolId} turn={turn} running={running} conversationId={view.conversationId} /> }));
}
headerActions.register({ id: "computer", order: 40, render: (view) => <ScreenHeader view={view} /> });
overlays.register({ id: "computer", render: () => <><ControlBar /><ScreenOverlayHost /></> });
settingsSections.register({ id: "computer", label: "Computer use", render: () => <ComputerSettings /> });

function PointButton({ view }: { view: CrewView }) {
  const { overview } = useComputer();
  if (!view.bot || placeOf(view.bot) !== "mac" || !overview?.settings.enabled || !view.conversationId) return null;
  const bot = view.bot;
  return <button type="button" className="icon-button" aria-label={`Point at the screen and ask ${bot.name}`} title="Point and ask"
    onClick={() => screenOverlay.open({ kind: "point", conversationId: bot.conversationId, chat: { kind: "bot", id: bot.id }, name: bot.name })}><Crosshair size={14} /></button>;
}
composerAccessories.register({ id: "computer-point", order: 40, render: ({ view }) => <PointButton view={view} /> });
chatMenuItems.register({ id: "computer-watch", label: "Watch the screen", order: 40,
  hidden: (record) => !("conversationId" in record) || !("role" in record) || placeOf(record) !== "mac",
  run: () => screenOverlay.open({ kind: "watch" }) });
