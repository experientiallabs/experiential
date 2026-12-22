import { Crosshair, ListChecks } from "lucide-react";
import { IconButton } from "../../ui/index.js";
import { ComputerSettings } from "../screen/ComputerSettings.js";
import { canSaveSteps, COMPUTER_TOOLS, FrameStrip, startSavingSteps } from "../screen/FrameStrip.js";
import { messageMenuItems } from "../slots/message-menu.js";
import { ScreenOverlayHost } from "../screen/Overlays.js";
import { ScreenDock } from "../screen/HandOff.js";
import { ScreenHeader } from "../screen/ScreenHeader.js";
import { PlaceChip } from "../screen/PlaceChip.js";
import { ScreenBoundary } from "../screen/ScreenBoundary.js";
import { ChatStarters } from "../screen/Starters.js";
import { emptyStates } from "../slots/empty.js";
import { mapCardExtras } from "../slots/map.js";
import { MapScreen } from "../screen/MapScreen.js";
import { RepeatedSteps } from "../screen/SavedSteps.js";
import { placeOf, ScreenTab } from "../screen/ScreenTab.js";
import { useEffect } from "react";
import { COMPUTER, computerApi, screenOverlay, useComputer, useSavedStepsSetting } from "../screen/state.js";
import { useCrewFeatureEvent } from "../view.js";
import { t as translate, useT } from "../locales/use-locale.js";
import { chatMenuItems } from "../slots/chat-menu.js";
import { composerAccessories, composerBanners } from "../slots/composer.js";
import { PointChips } from "../screen/PointChips.js";
import { DesktopSettingUp } from "../screen/SandboxPanel.js";
import { useComposerMenu } from "../composer/accessory-menu.js";
import { headerActions } from "../slots/header.js";
import { messageRenderers, toolRenderer } from "../slots/messages.js";
import { overlays } from "../slots/overlays.js";
import { openProfileTab, profileTabs } from "../slots/profile-tabs.js";
import { settingsSections } from "../slots/settings.js";
import type { CrewView } from "../slots/types.js";
import type { CrewChat } from "../../../shared.js";

// Local computer use: this Mac's screen and a private sandbox per bot.
profileTabs.register({ id: "screen", get label() { return translate("voice.features.screen"); }, appliesTo: ["bot"], order: 40, place: "settings",
  // A live panel tab while the bot uses a computer; its settings section otherwise.
  usePanel: ({ bot }) => placeOf(bot) !== "off", render: ({ bot, view }) => bot ? <ScreenBoundary key={bot.id}><ScreenTab bot={bot} report={view.report} /></ScreenBoundary> : null });
for (const tool of COMPUTER_TOOLS) {
  messageRenderers.register(toolRenderer({ id: `computer-${tool.replaceAll("_", "-")}`, tool,
    render: ({ toolId, turn, running, view }) => <FrameStrip toolId={toolId} turn={turn} running={running} conversationId={view.conversationId} botId={view.channel ? undefined : view.bot?.id} /> }));
}
// Saving a turn's computer steps is one entry in the reply's menu, never a button reserved under the card.
messageMenuItems.register({ id: "computer-save-steps", order: 41, appliesTo: ["bot"], icon: <ListChecks size={15} />, label: () => translate("browser.screen.frames.save"),
  hidden: ({ turn, running, chat }) => chat.kind !== "bot" || !canSaveSteps(turn, running), run: ({ turn }) => startSavingSteps(turn.id) });
headerActions.register({ id: "computer", order: 40, render: (view) => <ScreenHeader view={view} /> });
/** Tells the host which chat is open, so a capture from another app goes to it; shows its problems. */
function FocusReport({ view }: { view: CrewView }) {
  useSavedStepsSetting();
  const key = view.selected ? `${view.selected.kind}:${view.selected.id}` : "";
  useEffect(() => { void computerApi.focus(view.selected).catch(() => {}); }, [key]);
  useCrewFeatureEvent(COMPUTER, "problem", (payload) => view.report(String(payload)));
  // "Open in app" from the box beside the pointer opens that chat.
  useCrewFeatureEvent(COMPUTER, "open-chat", (payload) => { if (payload && typeof payload === "object") view.select(payload as CrewChat); });
  // The menu-bar note's fix: the bot's Screen tab, where access is allowed.
  useCrewFeatureEvent(COMPUTER, "open-screen", () => { setTimeout(() => openProfileTab("screen"), 50); });
  return null;
}
overlays.register({ id: "computer", render: (view) => <><FocusReport view={view} /><ScreenOverlayHost /></> });
// A hand-off request, or the screen held by the person, docks above the message box with the approvals.
composerBanners.register({ id: "computer-dock", order: 5, render: () => <ScreenDock /> });
// While a bot's private desktop is being made or started, its chat says so above the message box.
composerBanners.register({ id: "computer-desktop-setup", order: 6, render: ({ view }) => view.bot && !view.channel && (placeOf(view.bot) === "sandbox" || placeOf(view.bot) === "auto")
  ? <DesktopSettingUp key={view.bot.id} botId={view.bot.id} botName={view.bot.name} /> : null });
// Screen pictures added to the next message: chips inside the message box, beside attached pictures.
composerBanners.register({ id: "computer-points", order: 25, inside: true, render: ({ view }) => <PointChips view={view} /> });
settingsSections.register({ id: "computer", get label() { return translate("voice.features.computerUse"); }, render: () => <ComputerSettings /> });

function PointButton({ view }: { view: CrewView }) {
  const t = useT();
  const { overview } = useComputer();
  const bot = view.bot;
  const shown = !!bot && ["mac", "auto"].includes(placeOf(bot)) && !!overview?.settings.enabled && !!view.conversationId;
  const open = () => { if (bot) screenOverlay.open({ kind: "point", conversationId: bot.conversationId, chat: { kind: "bot", id: bot.id }, name: bot.name }); };
  // In the message box's "+" menu; elsewhere, its own button.
  const inMenu = useComposerMenu("computer-point", shown && bot ? [{ id: "computer-point", label: t("voice.features.pointAsk", { name: bot.name }), icon: <Crosshair size={15} />, run: open }] : null, 40);
  if (!shown || !bot || !overview || inMenu) return null;
  // Where hold-to-point works from any app, the button says so.
  const title = overview.settings.pointAnywhere && overview.platform === "darwin" ? t("screen.point.anywhere") : t("screen.point.title");
  return <IconButton label={t("voice.features.pointAsk", { name: bot.name })} title={title} icon={<Crosshair size={14} />}
    onClick={() => screenOverlay.open({ kind: "point", conversationId: bot.conversationId, chat: { kind: "bot", id: bot.id }, name: bot.name })} />;
}
composerAccessories.register({ id: "computer-point", order: 40, render: ({ view }) => <PointButton view={view} /> });
composerAccessories.register({ id: "computer-place", order: 41, render: ({ view }) => view.bot && !view.channel ? <PlaceChip bot={view.bot} report={view.report} /> : null });
chatMenuItems.register({ id: "computer-watch", get label() { return translate("voice.features.watchScreen"); }, order: 40,
  hidden: (record) => !("conversationId" in record) || !("role" in record) || placeOf(record) !== "mac",
  run: () => screenOverlay.open({ kind: "watch" }) });
// Ways to start in an empty bot chat; "Work on my computer" where the bot has one.
emptyStates.register({ id: "chat-starters", appliesTo: ["bot"], render: ({ bot, view }) => bot ? <ChatStarters bot={bot} view={view} /> : null });
// A small live screen on each computer-using bot's Team map card.
mapCardExtras.register({ id: "computer-screen", render: ({ bot, view }) => <MapScreen key={bot.id} bot={bot} view={view} /> });
messageRenderers.register(toolRenderer({ id: "computer-run-steps", tool: "computer_run_steps",
  render: ({ tool, view }) => <RepeatedSteps tool={tool} botId={view.channel ? undefined : view.bot?.id} /> }));
