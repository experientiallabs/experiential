import { Hash } from "lucide-react";
import type { CrewBot } from "../../shared.js";
import type { CrewActivity } from "./slots/types.js";
import { ShapeAvatar, type ShapeMotion } from "./avatars/ShapeAvatar.js";

/** A bot's initial: the first letter of its name; none yet for an empty name (a plain tinted circle, never "?"). */
export function initials(name: string): string {
  return ([...name.trim()][0] ?? "").toUpperCase();
}

export type AvatarState = "working" | "queued" | "approval";
/** The status dot for a chat's activity; unread is shown beside the row instead. */
export function avatarState(activity: CrewActivity | undefined): AvatarState | undefined {
  return activity?.awaitingApproval ? "approval" : activity?.working ? "working" : activity?.queued ? "queued" : undefined;
}

function Status({ state }: { state?: AvatarState }) {
  return state ? <span className="crew-avatar-status" data-state={state} /> : null;
}

/** How a shape's face moves for a status: approval has no motion (the status dot shows it). */
export function shapeMotion(state: AvatarState | undefined, paused: boolean | undefined): ShapeMotion | undefined {
  return state === "working" ? "working" : state === "queued" ? "queued" : state === "approval" ? undefined : paused ? "sleeping" : undefined;
}

/** The avatar sizes (inline 20, mention 24, message 32, row 36, hero 64), as `ui/Avatar` draws them. */
export type AvatarSize = 20 | 24 | 32 | 36 | 64;
const SIZES: readonly AvatarSize[] = [20, 24, 32, 36, 64];
const INITIAL: Record<AvatarSize, number> = { 20: 9, 24: 11, 32: 14, 36: 16, 64: 28 };
/** The nearest size on the avatar scale, for callers that still pass an off-scale size. */
export function avatarSize(size: number): AvatarSize {
  return SIZES.reduce((best, step) => Math.abs(step - size) < Math.abs(best - size) ? step : best, 32 as AvatarSize);
}

/** A bot's face: the same circle, sizes and initial weight as `ui/Avatar`, plus shape faces and pictures. */
export function BotAvatar({ bot, size: given = 32, state }: { bot: Pick<CrewBot, "name" | "color"> & Partial<Pick<CrewBot, "avatar" | "paused">>; size?: number; state?: AvatarState }) {
  const size = avatarSize(given);
  const avatar = bot.avatar;
  if (avatar?.kind === "shape") {
    return <span aria-hidden="true" className="crew-avatar" data-color={bot.color} data-shape={avatar.shape} style={{ width: size, height: size }}>
      <ShapeAvatar avatar={avatar} color={bot.color} motion={shapeMotion(state, bot.paused)} />
      <Status state={state} />
    </span>;
  }
  const image = avatar?.kind === "image" ? avatar.dataUrl : null;
  return <span aria-hidden="true" className="crew-avatar" data-color={bot.color} style={{ width: size, height: size, fontSize: INITIAL[size] }}>
    {image ? <img src={image} alt="" /> : initials(bot.name)}
    <Status state={state} />
  </span>;
}

export function ChannelAvatar({ size: given = 32, state }: { size?: number; state?: AvatarState }) {
  const size = avatarSize(given);
  return <span aria-hidden="true" className="crew-avatar" data-channel="" style={{ width: size, height: size }}>
    <Hash size={Math.round(size * 0.5)} />
    <Status state={state} />
  </span>;
}
