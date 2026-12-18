import type { CrewBot, CrewChannel, CrewChat, CrewRoster } from "../../shared.js";
import type { CrewFeatureContext, CrewRunPlan } from "../crew-features/types.js";

/**
 * Paused bots and channels. A pause is kept on the record in the sharing feature's extension
 * (`extensions.share.paused`), so it survives restarts without a roster format change, and it is
 * enforced where every run starts: the feature's instructions hook refuses a paused chat, for the
 * window, triggers and the control socket alike. Work already running keeps going; `stop` ends it.
 */
export interface ShareExtension { paused?: { at: number } }

export const extensionOf = (record: CrewBot | CrewChannel): ShareExtension => {
  const value = record.extensions.share;
  return value && typeof value === "object" && !Array.isArray(value) ? value as ShareExtension : {};
};
export const isPaused = (record: CrewBot | CrewChannel): boolean => extensionOf(record).paused !== undefined;

/** Why this run may not start, or null. A channel is held when it, or the bot that would answer, is paused. */
export function pauseRefusal(plan: CrewRunPlan): string | null {
  if (plan.channel && isPaused(plan.channel)) return `The channel “${plan.channel.name}” is paused. Resume it to send messages (exp-code crew channels resume, or Settings, Sharing).`;
  if (isPaused(plan.speaker)) return `${plan.speaker.name} is paused. Resume it to send messages (exp-code crew bots resume, or Settings, Sharing).`;
  return null;
}

/** Pauses or resumes one bot or channel; returns whether it changed. */
export async function setPaused(ctx: CrewFeatureContext, chat: CrewChat, paused: boolean, now = Date.now()): Promise<boolean> {
  const roster = ctx.roster();
  const record = chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.channels.find((channel) => channel.id === chat.id);
  if (!record) throw new Error(chat.kind === "bot" ? "This bot no longer exists." : "This channel no longer exists.");
  if (isPaused(record) === paused) return false;
  const { paused: _old, ...rest } = extensionOf(record);
  const next: ShareExtension = paused ? { ...rest, paused: { at: now } } : rest;
  await ctx.setExtension(chat, Object.keys(next).length ? next : undefined);
  return true;
}

/** Every paused record, for Settings and `status`. */
export function pausedChats(roster: CrewRoster): { kind: "bot" | "channel"; id: string; name: string; at: number }[] {
  return [
    ...roster.bots.filter(isPaused).map((bot) => ({ kind: "bot" as const, id: bot.id, name: bot.name, at: extensionOf(bot).paused!.at })),
    ...roster.channels.filter(isPaused).map((channel) => ({ kind: "channel" as const, id: channel.id, name: channel.name, at: extensionOf(channel).paused!.at })),
  ];
}
