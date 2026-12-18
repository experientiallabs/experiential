import { Hash } from "lucide-react";
import type { CrewBot } from "../../shared.js";
import type { CrewActivity } from "./slots/types.js";

/** A bot's initial: the first letter of its name. */
export function initials(name: string): string {
  return ([...name.trim()][0] ?? "?").toUpperCase();
}

export type AvatarState = "working" | "queued" | "approval";
/** The status dot for a chat's activity; unread is shown beside the row instead. */
export function avatarState(activity: CrewActivity | undefined): AvatarState | undefined {
  return activity?.awaitingApproval ? "approval" : activity?.working ? "working" : activity?.queued ? "queued" : undefined;
}

function Status({ state }: { state?: AvatarState }) {
  return state ? <span className="crew-avatar-status" data-state={state} /> : null;
}

export function BotAvatar({ bot, size = 32, state }: { bot: Pick<CrewBot, "name" | "color"> & Partial<Pick<CrewBot, "avatar">>; size?: number; state?: AvatarState }) {
  const image = bot.avatar?.kind === "image" ? bot.avatar.dataUrl : null;
  const shape = bot.avatar?.kind === "image" ? bot.avatar.shape : undefined;
  return <span aria-hidden="true" className="crew-avatar" data-color={bot.color} data-shape={shape} style={{ width: size, height: size, fontSize: Math.round(size * 0.44) }}>
    {image ? <img src={image} alt="" /> : initials(bot.name)}
    <Status state={state} />
  </span>;
}

export function ChannelAvatar({ size = 32, state }: { size?: number; state?: AvatarState }) {
  return <span aria-hidden="true" className="crew-avatar" data-channel="" style={{ width: size, height: size }}>
    <Hash size={Math.round(size * 0.5)} />
    <Status state={state} />
  </span>;
}
