import { headerActions } from "../../slots/header.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { composerAddons } from "../../slots/composer.js";
import { timelineSources, turnDecorations } from "../../slots/turns.js";
import { settingsSections } from "../../slots/settings.js";
import { mainViews } from "../../slots/main-views.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { ExchangeLine, HandoffResult, SubagentCards } from "./handoffs.js";
import { RoomFeed } from "./feed.js";
import { feedOn } from "./feed-state.js";
import { RoomHeader } from "./header.js";
import { RoomTab } from "./tab.js";
import { GoalToggle, MentionMenu } from "./composer.js";
import { afterTurn, relayAbove, roomRows, runMeta } from "./transcript.js";
import { RoutingSection } from "./settings.js";
import { channelMembers, isDm, placeholder, relayed, visibleText } from "./model.js";
import { t } from "../../locales/use-locale.js";

// Channels: who answers, rounds, mentions and "Finish together". The host side is main/crew-features/rooms.ts.
headerActions.register({ id: "rooms", order: 10, render: (view) => view.channel ? <RoomHeader view={view} /> : null });
profileTabs.register({ id: "rooms", order: 10, get label() { return t("teams.room.tab"); }, appliesTo: ["channel"], render: ({ channel, view }) => channel ? <RoomTab channel={channel} view={view} /> : null });
composerAddons.register({
  id: "rooms-mentions", order: 10, mentions: true,
  placeholder: ({ view }) => view.channel ? placeholder(view.channel, channelMembers(view.channel, view.roster.bots).find((bot) => bot.id === view.channel!.leadId)) : undefined,
  render: (props) => props.chat.kind === "channel" ? <MentionMenu {...props} /> : null,
});
composerAddons.register({ id: "rooms-goal", order: 20, render: (props) => <GoalToggle {...props} /> });
turnDecorations.register({
  id: "rooms",
  hidePrompt: (props) => relayed(runMeta(props)),
  text: (text, props) => props.view.channel ? visibleText(text) : text,
  above: relayAbove,
  below: afterTurn,
});
timelineSources.register({ id: "rooms", rows: roomRows });
settingsSections.register({ id: "rooms", get label() { return t("crew.sidebar.channels"); }, render: (view) => <RoutingSection view={view} /> });
mainViews.register({ id: "rooms-feed", applies: (view) => !!view.channel && !isDm(view.channel) && feedOn(view.channel.id), render: (view) => <RoomFeed key={view.channel!.id} view={view} /> });
// Hand-offs: the subagent tool as one card per task, a department hand-off, and the live exchange line.
messageRenderers.register(toolRenderer({ id: "rooms-subagent", tool: "subagent", render: ({ toolId, turn, running, view }) => <SubagentCards toolId={toolId} turn={turn} running={running} view={view} /> }));
messageRenderers.register(toolRenderer({ id: "rooms-hand-off", tool: "hand_off", render: ({ tool, view }) => <HandoffResult args={tool.args} output={tool.output} done={tool.done} error={tool.error} view={view} /> }));
composerAddons.register({ id: "rooms-exchange", order: 5, render: (props) => <ExchangeLine {...props} /> });
