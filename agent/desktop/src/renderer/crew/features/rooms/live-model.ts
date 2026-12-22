import type { Assignment } from "../../../../main/crew-features/assignments.js";
import type { CrewBot, CrewChannel, CrewRoster, ToolApproval, Turn } from "../../../../shared.js";
import { crewAgentName } from "../../../../shared.js";
import { isDm } from "./model.js";

/** How long an ended hand-off keeps its line above the message box ("Orin answered in 12s"). */
export const ENDED_LINE_MS = 30_000;

/** What the team is doing for the lead's last request, as one line above the message box. */
export type LiveKind = "working" | "queued" | "asking" | "answered" | "outOfTime" | "failed" | "stopped";
export interface LiveLine {
  kind: LiveKind;
  /** The teammates this line is about, in the order they were handed work. */
  names: string[];
  /** Who handed them the work. */
  lead: string;
  /** When the work started (working, queued) or how long it took in whole seconds (ended). */
  since: number;
  seconds?: number;
}

const OPEN = new Set<Assignment["status"]>(["queued", "working", "needs_input", "waiting"]);
const started = (record: Assignment) => record.startedAt ?? record.createdAt;

/**
 * The line for a conversation's hand-offs: the latest request's open hand-offs (working first, then
 * waiting their turn, then asking), else its last ended one for `ENDED_LINE_MS`. Null when nothing shows.
 */
export function liveLine(records: readonly Assignment[], now: number): LiveLine | null {
  if (!records.length) return null;
  const latest = records.reduce((a, b) => (b.createdAt >= a.createdAt ? b : a));
  const request = records.filter((record) => record.rootId === latest.rootId);
  const lead = latest.requester.name;
  const names = (list: Assignment[]) => [...new Set(list.map((record) => record.assignee.name))];
  const open = request.filter((record) => OPEN.has(record.status));
  for (const [kind, statuses] of [["working", ["working"]], ["queued", ["queued"]], ["asking", ["needs_input", "waiting"]]] as const) {
    const list = open.filter((record) => (statuses as readonly string[]).includes(record.status));
    if (list.length) return { kind, names: names(list), lead, since: Math.min(...list.map(started)) };
  }
  // A task handed back with the person's answer continues as a new record: its parent is not the ending to show.
  const ended = request.filter((record) => record.endedAt !== undefined && !/continued as/.test(record.outcome ?? ""));
  if (!ended.length) return null;
  const last = ended.reduce((a, b) => ((b.endedAt ?? 0) >= (a.endedAt ?? 0) ? b : a));
  if (now - (last.endedAt ?? 0) > ENDED_LINE_MS) return null;
  const kind: LiveKind = last.status === "done" ? "answered" : last.status === "cancelled" ? "stopped"
    : last.outcome === "expired" || last.outcome === "turn limit" ? "outOfTime" : "failed";
  return { kind, names: [last.assignee.name], lead, since: started(last), seconds: Math.max(1, Math.round(((last.endedAt ?? now) - started(last)) / 1000)) };
}

/** A bot's own bot-to-bot channel with another bot, the way talk_to_bot finds it. */
export function directChannelOf(roster: CrewRoster, a: string, b: string): CrewChannel | undefined {
  return roster.channels.find((channel) => isDm(channel) && new Set([channel.leadId, ...channel.memberIds]).size === 2
    && [a, b].every((id) => channel.leadId === id || channel.memberIds.includes(id)));
}

/** The bot a talk_to_bot call named, by name or @name. */
export function botNamed(bots: readonly CrewBot[], value: unknown, besides?: string): CrewBot | undefined {
  if (typeof value !== "string") return undefined;
  const wanted = crewAgentName({ name: value.replace(/^@/, "") });
  return bots.find((bot) => crewAgentName(bot) === wanted && bot.id !== besides);
}

/** The channel a talk_to_bot or post_to_room call sent words into, once it exists. */
export function sentTo(roster: CrewRoster, speakerId: string | undefined, tool: { name: string; args: Record<string, unknown> }): CrewChannel | undefined {
  if (tool.name === "post_to_room") return roster.channels.find((channel) => channel.id === tool.args.room_id);
  if (tool.name !== "talk_to_bot" || !speakerId) return undefined;
  const other = botNamed(roster.bots, tool.args.bot, speakerId);
  return other ? directChannelOf(roster, speakerId, other.id) : undefined;
}

/**
 * Channels this chat sent words into (talk_to_bot, post_to_room) whose own turn now waits for the
 * person's approval there: the chat that caused it says so, and one click opens it.
 */
export function approvalsElsewhere(turns: readonly Turn[], roster: CrewRoster, speakerId: string | undefined, reviews: readonly ToolApproval[], here: string | null): CrewChannel[] {
  const targets = new Map<string, CrewChannel>();
  for (const turn of turns) {
    for (const event of turn.events) {
      if (event.type !== "tool_start" || (event.name !== "talk_to_bot" && event.name !== "post_to_room")) continue;
      const channel = sentTo(roster, speakerId, event);
      if (channel && channel.conversationId !== here) targets.set(channel.conversationId, channel);
    }
  }
  return [...targets.values()].filter((channel) => reviews.some((review) => review.conversationId === channel.conversationId));
}
