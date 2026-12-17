import { Users } from "lucide-react";
import type { CrewBot } from "../../shared.js";

/** A bot's initial: the first letter of its name. */
export function initials(name: string): string {
  return ([...name.trim()][0] ?? "?").toUpperCase();
}

export function BotAvatar({ bot, size = 32, state }: { bot: Pick<CrewBot, "name" | "color">; size?: number; state?: "working" | "idle" }) {
  return <span aria-hidden="true" className="crew-avatar" data-color={bot.color} style={{ width: size, height: size, fontSize: Math.round(size * 0.44) }}>
    {initials(bot.name)}
    {state && <span className="crew-avatar-status" data-state={state} />}
  </span>;
}

export function TeamAvatar({ size = 32, state }: { size?: number; state?: "working" | "idle" }) {
  return <span aria-hidden="true" className="crew-avatar" data-team="" style={{ width: size, height: size }}>
    <Users size={Math.round(size * 0.5)} />
    {state && <span className="crew-avatar-status" data-state={state} />}
  </span>;
}
