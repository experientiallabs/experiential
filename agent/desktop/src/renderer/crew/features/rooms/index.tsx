import { headerActions } from "../../slots/header.js";
import { profileTabs } from "../../slots/profile-tabs.js";
import { composerAddons } from "../../slots/composer.js";
import { timelineSources, turnDecorations } from "../../slots/turns.js";
import { settingsSections } from "../../slots/settings.js";
import { mainViews } from "../../slots/main-views.js";
import { RoomFeed } from "./feed.js";
import { feedOn } from "./feed-state.js";
import { RoomHeader } from "./header.js";
import { RoomTab } from "./tab.js";
import { GoalToggle, MentionMenu } from "./composer.js";
import { afterTurn, relayAbove, roomRows, runMeta } from "./transcript.js";
import { RoutingSection } from "./settings.js";
import { channelMembers, isDm, placeholder, relayed, visibleText } from "./model.js";

// Channels: who answers, rounds, mentions and "Finish together". The host side is main/crew-features/rooms.ts.
headerActions.register({ id: "rooms", order: 10, render: (view) => view.channel ? <RoomHeader view={view} /> : null });
profileTabs.register({ id: "rooms", order: 10, label: "Room", appliesTo: ["channel"], render: ({ channel, view }) => channel ? <RoomTab channel={channel} view={view} /> : null });
composerAddons.register({
  id: "rooms-mentions", order: 10,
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
settingsSections.register({ id: "rooms", label: "Channels", render: (view) => <RoutingSection view={view} /> });
mainViews.register({ id: "rooms-feed", applies: (view) => !!view.channel && !isDm(view.channel) && feedOn(view.channel.id), render: (view) => <RoomFeed key={view.channel!.id} view={view} /> });
