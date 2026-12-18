import { Crosshair } from "lucide-react";
import { ComputerSettings } from "../screen/ComputerSettings.js";
import { COMPUTER_TOOLS, FrameStrip } from "../screen/FrameStrip.js";
import { ControlBar, ScreenOverlayHost } from "../screen/Overlays.js";
import { ScreenHeader } from "../screen/ScreenHeader.js";
import { PlaceChip } from "../screen/PlaceChip.js";
import { ScreenBoundary } from "../screen/ScreenBoundary.js";
import { placeOf, ScreenTab } from "../screen/ScreenTab.js";
import { useEffect } from "react";
import { COMPUTER, computerApi, screenOverlay, useComputer } from "../screen/state.js";
import { useCrewFeatureEvent } from "../view.js";
import { t as translate, useT } from "../locales/use-locale.js";
import { chatMenuItems } from "../slots/chat-menu.js";
import { composerAccessories } from "../slots/composer.js";
import { headerActions } from "../slots/header.js";
import { messageRenderers, toolRenderer } from "../slots/messages.js";
import { overlays } from "../slots/overlays.js";
import { profileTabs } from "../slots/profile-tabs.js";
import { settingsSections } from "../slots/settings.js";
import type { CrewView } from "../slots/types.js";
import type { CrewChat } from "../../../shared.js";

// Local computer use: this Mac's screen and a private sandbox per bot.
profileTabs.register({ id: "screen", get label() { return translate("voice.features.screen"); }, appliesTo: ["bot"], order: 40, render: ({ bot, view }) => bot ? <ScreenBoundary key={bot.id}><ScreenTab bot={bot} report={view.report} /></ScreenBoundary> : null });
for (const tool of COMPUTER_TOOLS) {
  messageRenderers.register(toolRenderer({ id: `computer-${tool.replaceAll("_", "-")}`, tool,
    render: ({ toolId, turn, running, view }) => <FrameStrip toolId={toolId} turn={turn} running={running} conversationId={view.conversationId} botId={view.channel ? undefined : view.bot?.id} /> }));
}
headerActions.register({ id: "computer", order: 40, render: (view) => <ScreenHeader view={view} /> });
/** Tells the host which chat is open, so a capture from another app goes to it; shows its problems. */
function FocusReport({ view }: { view: CrewView }) {
  const key = view.selected ? `${view.selected.kind}:${view.selected.id}` : "";
  useEffect(() => { void computerApi.focus(view.selected).catch(() => {}); }, [key]);
  useCrewFeatureEvent(COMPUTER, "problem", (payload) => view.report(String(payload)));
  // "Open in app" from the box beside the pointer opens that chat.
  useCrewFeatureEvent(COMPUTER, "open-chat", (payload) => { if (payload && typeof payload === "object") view.select(payload as CrewChat); });
  return null;
}
overlays.register({ id: "computer", render: (view) => <><FocusReport view={view} /><ControlBar /><ScreenOverlayHost /></> });
settingsSections.register({ id: "computer", get label() { return translate("voice.features.computerUse"); }, render: () => <ComputerSettings /> });

function PointButton({ view }: { view: CrewView }) {
  const { overview } = useComputer();
  const t = useT();
  if (!view.bot || !["mac", "auto"].includes(placeOf(view.bot)) || !overview?.settings.enabled || !view.conversationId) return null;
  const bot = view.bot;
  return <button type="button" className="icon-button" aria-label={t("voice.features.pointAsk", { name: bot.name })} title={t("voice.features.pointAskShort")}
    onClick={() => screenOverlay.open({ kind: "point", conversationId: bot.conversationId, chat: { kind: "bot", id: bot.id }, name: bot.name })}><Crosshair size={14} /></button>;
}
composerAccessories.register({ id: "computer-point", order: 40, render: ({ view }) => <PointButton view={view} /> });
composerAccessories.register({ id: "computer-place", order: 41, render: ({ view }) => view.bot && !view.channel ? <PlaceChip bot={view.bot} report={view.report} /> : null });
chatMenuItems.register({ id: "computer-watch", get label() { return translate("voice.features.watchScreen"); }, order: 40,
  hidden: (record) => !("conversationId" in record) || !("role" in record) || placeOf(record) !== "mac",
  run: () => screenOverlay.open({ kind: "watch" }) });
