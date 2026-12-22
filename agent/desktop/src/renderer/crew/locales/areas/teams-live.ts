/** English text of the team's live line, the exchange view, where bots sent words, and channel descriptions and filters (GP-13, GP-14); merged into `en`. */
import type { PackLocale } from "../index.js";
import { teamsLivePackList } from "./teams-live-packs.js";

export const teamsLiveEn = {
  "teams.live.region": "Team activity",
  "teams.live.asking": "{lead} is asking {names}",
  "teams.live.working": "working, {time}",
  "teams.live.queued": "waiting for a free slot",
  "teams.live.question": "a question is waiting",
  "teams.live.answered": "{name} answered in {time}",
  "teams.live.outOfTime": "{name} ran out of time",
  "teams.live.failed": "{name} could not finish",
  "teams.live.stopped": "{name} was stopped",
  "teams.live.stopLabel": "Stop the team's work",
  "teams.live.approvalElsewhere": "Waiting on your approval in {name}",
  "teams.live.open": "Open",
  "teams.live.notSent": "Could not send to {name}",
  "teams.live.sentToBot": "Sent to {name}",
  "teams.live.postedIn": "Posted in {name}",
  "teams.live.openChannel": "Open {name}",
  "teams.exchange.label": "Exchange with {name}",
  "teams.exchange.queued": "{name} is waiting its turn.",
  "teams.exchange.working": "{name} is working on it.",
  "teams.exchange.failed": "{name} could not finish.",
  "teams.exchange.stopped": "{name} was stopped before replying.",
  "teams.exchange.empty": "{name} finished without a reply.",
  "teams.exchange.started": "{name} started at {time}",
  "teams.exchange.tools": "{name} used {tools}",
  "teams.exchange.ended": "Ended at {time}",
  "teams.channel.membersChanged": "Members changed while you edited. Review and save again.",
  "teams.channel.editDescription": "Edit description",
  "teams.room.description": "Description",
  "teams.room.descriptionHint": "One line under the channel's name.",
  "teams.room.descriptionPlaceholder": "What this channel is for",
  "teams.feed.filter": "Show threads",
  "teams.feed.filterAll": "All",
  "teams.feed.filterPinned": "Pinned",
  "teams.feed.noPinned": "No pinned threads.",
  "teams.rooms.faceElsewhere": "{name} is working in another chat",
} as const;

/** One language's text for every key of `teamsLiveEn`. */
export type TeamsLivePack = Record<keyof typeof teamsLiveEn, string>;
/** Every language but English and Dutch (Dutch keeps its own late pack). */
export const teamsLivePacks: Record<PackLocale, TeamsLivePack> = teamsLivePackList;
