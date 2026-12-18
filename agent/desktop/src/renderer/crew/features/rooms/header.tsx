import type { CrewBot, CrewChannel, CrewResponder } from "../../../../shared.js";
import { BotAvatar } from "../../Avatar.js";
import type { CrewView } from "../../slots/types.js";
import { channelMembers, faces, responderOptions } from "./model.js";
import { useRoomState } from "./store.js";

/** Saves who answers; choosing another lead makes the old lead a member. */
export async function saveResponder(view: CrewView, channel: CrewChannel, responder: CrewResponder, leadId = channel.leadId): Promise<void> {
  const memberIds = [channel.leadId, ...channel.memberIds].filter((id) => id !== leadId);
  try {
    await window.desktop.crew.saveChannel(channel.id, { name: channel.name, leadId, memberIds, instructions: channel.instructions, folder: channel.folder, responder });
    await view.refresh();
  } catch (error) { view.report((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); }
}

function Faces({ members, channel }: { members: CrewBot[]; channel: CrewChannel }) {
  const room = useRoomState(channel.id);
  const list = faces(members, room);
  const shown = list.slice(0, 3), more = list.length - shown.length;
  return <span className="crew-room-faces" role="group" aria-label={`${list.length} bots in ${channel.name}`}>
    {shown.map((face) => <span key={face.bot.id} className="crew-room-face" data-state={face.state} title={face.title} aria-label={face.title}>
      <BotAvatar bot={face.bot} size={22} state={face.state === "working" ? "working" : undefined} />
    </span>)}
    {more > 0 && <span className="crew-room-face-more" title={list.slice(3).map((face) => face.title).join("\n")}>+{more}</span>}
  </span>;
}

/** The header of an open channel: its members' faces and who answers. */
export function RoomHeader({ view }: { view: CrewView }) {
  const channel = view.channel;
  if (!channel) return null;
  const members = channelMembers(channel, view.roster.bots);
  const value = channel.responder === "lead" ? `lead:${channel.leadId}` : channel.responder;
  return <span className="flex items-center gap-2">
    <Faces members={members} channel={channel} />
    <select className="crew-room-select" aria-label="Who responds" value={value} title="Who answers a message that mentions no one"
      onChange={(event) => {
        const [kind, id] = event.target.value.split(":") as [CrewResponder | "lead", string | undefined];
        void saveResponder(view, channel, kind, kind === "lead" ? id : undefined);
      }}>
      <optgroup label="Lead">{members.map((bot) => <option key={bot.id} value={`lead:${bot.id}`}>Lead: {bot.name}</option>)}</optgroup>
      <optgroup label="Everyone in the channel">
        {responderOptions.filter((option) => option.value !== "lead").map((option) => <option key={option.value} value={option.value}>{option.label("")}</option>)}
      </optgroup>
    </select>
  </span>;
}
