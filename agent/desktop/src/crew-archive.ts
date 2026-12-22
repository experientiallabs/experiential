/**
 * Whether a bot may be archived now, shared by the host (which refuses) and the window (which shows
 * the reason on the Archive menu item instead of offering an action that fails).
 */
import type { CrewBot, CrewChannel } from "./shared.js";

/** Why a bot cannot be archived: it leads channels (their names), or it is the last bot still active. */
export type ArchiveRefusal = { kind: "leads"; channels: string[] } | { kind: "last" };

export function archiveRefusal(roster: { bots: readonly Pick<CrewBot, "id" | "archivedAt">[]; channels: readonly Pick<CrewChannel, "name" | "leadId">[] }, botId: string): ArchiveRefusal | null {
  const leads = roster.channels.filter((channel) => channel.leadId === botId).map((channel) => channel.name);
  if (leads.length) return { kind: "leads", channels: leads };
  const active = roster.bots.filter((bot) => bot.archivedAt === null);
  if (active.length === 1 && active[0]!.id === botId) return { kind: "last" };
  return null;
}
