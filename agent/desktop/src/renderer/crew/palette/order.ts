import type { CrewBot, CrewChat, CrewRoster } from "../../../shared.js";

/** Bots the sidebar lists, in its order (the roster's): not archived, not hidden. */
export function sidebarBots(roster: CrewRoster): CrewBot[] {
  return roster.bots.filter((bot) => !bot.archivedAt && !bot.hidden);
}

/** Every chat the sidebar lists, in its order: bots, then channels. */
export function sidebarChats(roster: CrewRoster): CrewChat[] {
  return [
    ...sidebarBots(roster).map((bot): CrewChat => ({ kind: "bot", id: bot.id })),
    ...roster.channels.map((channel): CrewChat => ({ kind: "channel", id: channel.id })),
  ];
}

const position = (order: readonly CrewChat[], current: CrewChat | null) =>
  current ? order.findIndex((chat) => chat.kind === current.kind && chat.id === current.id) : -1;

/** The chat `step` places from the open one, wrapping; from nothing open, the first (or last) one. */
export function stepChat(order: readonly CrewChat[], current: CrewChat | null, step: 1 | -1): CrewChat | null {
  if (!order.length) return null;
  const at = position(order, current);
  if (at < 0) return step > 0 ? order[0]! : order[order.length - 1]!;
  return order[(at + step + order.length) % order.length]!;
}

/** The next (or previous) chat after the open one that `wanted` picks, wrapping; never the open one itself. */
export function stepToWanted(order: readonly CrewChat[], current: CrewChat | null, step: 1 | -1, wanted: (chat: CrewChat) => boolean): CrewChat | null {
  const at = position(order, current);
  const start = at < 0 ? (step > 0 ? -1 : order.length) : at;
  for (let offset = 1; offset <= order.length; offset += 1) {
    const index = (((start + step * offset) % order.length) + order.length) % order.length;
    if (index !== at && wanted(order[index]!)) return order[index]!;
  }
  return null;
}
