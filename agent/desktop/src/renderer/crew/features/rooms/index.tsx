import { headerActions } from "../../slots/header.js";
import { overlays } from "../../slots/overlays.js";
import { BotDeletedToast } from "./deleted-toast.js";
import "./plan-card.js";
import "./reactions.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { composerAddons, composerBanners, composerGoals } from "../../slots/composer.js";
import { timelineSources, turnDecorations } from "../../slots/turns.js";
import { settingsSections } from "../../slots/settings.js";
import { mainViews } from "../../slots/main-views.js";
import { messageRenderers, toolRenderer } from "../../slots/messages.js";
import { HandoffResult, SubagentCards } from "./handoffs.js";
import { TeamActivity } from "./live.js";
import { SentRow } from "./sent.js";
import { RoomFeed } from "./feed.js";
import { feedOn } from "./feed-state.js";
import { RoomHeader } from "./header.js";
import { RoomTab } from "./tab.js";
import { ChannelActivity, ChannelThreads } from "./panel.js";
import { MentionMenu } from "./composer.js";
import { afterTurn, passedTurn, relayAbove, roomRows, routingHead, runMeta } from "./transcript.js";
import { RoutingSection } from "./settings.js";
import { channelMembers, isDm, placeholder, relayed, responderSummary, visibleText } from "./model.js";
import { t } from "../../locales/use-locale.js";

// Channels: who answers, rounds, mentions and "Finish together". The host side is main/crew-features/rooms.ts.
headerActions.register({ id: "rooms", order: 10, render: (view) => view.channel ? <RoomHeader view={view} /> : null });
// A channel's panel: what it is doing (Activity, Threads); its Room settings sit behind the gear.
profileTabs.register({ id: "room-activity", order: 1, get label() { return t("shellui.panel.tab.activity"); }, appliesTo: ["channel"], place: "panel",
  render: ({ channel, view }) => channel ? <ChannelActivity key={channel.id} channel={channel} view={view} /> : null });
profileTabs.register({ id: "room-threads", order: 2, get label() { return t("shellui.panel.tab.threads"); }, appliesTo: ["channel"], place: "panel",
  render: ({ channel, view }) => channel ? <ChannelThreads key={channel.id} channel={channel} view={view} /> : null });
profileTabs.register({ id: "rooms", order: 10, get label() { return t("teams.room.tab"); }, appliesTo: ["channel"], place: "settings",
  summary: ({ channel, view }) => channel ? responderSummary(channel, view.roster.bots) : undefined, render: ({ channel, view }) => channel ? <RoomTab channel={channel} view={view} /> : null });
composerAddons.register({
  id: "rooms-mentions", order: 10, mentions: true,
  placeholder: ({ view }) => view.channel ? placeholder(view.channel, channelMembers(view.channel, view.roster.bots).find((bot) => bot.id === view.channel!.leadId)) : undefined,
  render: (props) => props.chat.kind === "channel" ? <MentionMenu {...props} /> : null,
});
// "Work until done" and /goal in a channel start the team goal run ("Finish together"): the room engine reads the /goal message.
composerGoals.register({ id: "rooms-goal", applies: ({ chat }) => chat.kind === "channel",
  start: async (text, { chat, view }) => { await window.desktop.crew.send(chat, `/goal ${text}`); void view.refresh(); } });
turnDecorations.register({
  id: "rooms",
  hidePrompt: (props) => relayed(runMeta(props)),
  // A member that passed says so in one row ("Wren passed."): no empty message above it.
  hideReply: (props) => passedTurn(props),
  text: (text, props) => props.view.channel ? visibleText(text) : text,
  above: relayAbove,
  below: afterTurn,
  head: routingHead,
});
timelineSources.register({ id: "rooms", rows: roomRows });
settingsSections.register({ id: "rooms", order: 45, get label() { return t("crew.sidebar.channels"); }, render: (view) => <RoutingSection view={view} /> });
mainViews.register({ id: "rooms-feed", applies: (view) => !!view.channel && !isDm(view.channel) && feedOn(view.channel.id), render: (view) => <RoomFeed key={view.channel!.id} view={view} /> });
// Hand-offs: the subagent tool as one card per task, and a department hand-off. The card is the one status; the message box keeps the one Stop.
messageRenderers.register(toolRenderer({ id: "rooms-subagent", tool: "subagent", render: ({ toolId, turn, running, view }) => <SubagentCards toolId={toolId} turn={turn} running={running} view={view} /> }));
// A bot a lead deleted on the user's Delete gets the menu's Undo toast.
overlays.register({ id: "rooms-bot-deleted", render: (view) => <BotDeletedToast view={view} /> });
messageRenderers.register(toolRenderer({ id: "rooms-hand-off", tool: "hand_off", render: ({ tool, view }) => <HandoffResult args={tool.args} output={tool.output} done={tool.done} error={tool.error} view={view} /> }));
// The team's live line above the message box (who is asking whom, an approval waiting in another chat), and where talk_to_bot / post_to_room sent words.
composerBanners.register({ id: "rooms-live", order: 4, render: ({ view }) => <TeamActivity view={view} /> });
for (const tool of ["talk_to_bot", "post_to_room"]) messageRenderers.register(toolRenderer({ id: `rooms-sent-${tool.replaceAll("_", "-")}`, tool, render: ({ tool: call, view }) => <SentRow tool={call} view={view} /> }));
