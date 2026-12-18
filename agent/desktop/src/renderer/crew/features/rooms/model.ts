import { crewAgentName, type CrewBot, type CrewChannel, type CrewResponder } from "../../../../shared.js";
import { GOAL_BLOCK, type GoalRun, type RoomRunMeta, type RoomState } from "../../../../crew-rooms.js";

/** A channel's members, lead first. */
export function channelMembers(channel: CrewChannel, bots: readonly CrewBot[]): CrewBot[] {
  return [channel.leadId, ...channel.memberIds].flatMap((id) => bots.filter((bot) => bot.id === id));
}

export type FaceState = "working" | "queued" | "held" | undefined;
export interface Face { bot: CrewBot; state: FaceState; title: string }

/** Members as header faces: the one answering first, then those queued in this round, then held, then the rest. */
export function faces(members: readonly CrewBot[], room: RoomState | null): Face[] {
  const held = new Set(room?.settings.holds ?? []);
  const waiting = room?.waiting ?? [];
  const rank = (bot: CrewBot) => bot.id === room?.current ? 0 : waiting.includes(bot.id) ? 1 + waiting.indexOf(bot.id) / 100 : held.has(bot.id) ? 2 : 3;
  return [...members].map((bot, index) => ({ bot, index })).sort((a, b) => rank(a.bot) - rank(b.bot) || a.index - b.index).map(({ bot }) => {
    if (bot.id === room?.current) return { bot, state: "working", title: `${bot.name}: working…` };
    if (waiting.includes(bot.id)) return { bot, state: "queued", title: `${bot.name}: queued, ${waiting.indexOf(bot.id) + 1} of ${waiting.length}` };
    if (held.has(bot.id)) return { bot, state: "held", title: `${bot.name}: held (stopped by you)` };
    return { bot, state: undefined, title: bot.name };
  });
}

/** The message box's placeholder for a channel, by who answers. */
export function placeholder(channel: CrewChannel, lead: CrewBot | undefined): string {
  if ((channel.extensions.rooms as { dm?: boolean } | undefined)?.dm) return "Reply here to continue the bot-to-bot conversation";
  switch (channel.responder) {
    case "everyone": return "Message everyone · @ to choose";
    case "mentioned": return "@ to bring a bot in";
    case "auto": return "A small model picks who responds · @ to choose";
    default: return `${lead?.name ?? "The lead"} responds · @ to choose someone else`;
  }
}

export const responderOptions: { value: CrewResponder; label: (lead: string) => string; hint: string }[] = [
  { value: "lead", label: (lead) => `Lead: ${lead}`, hint: "Plain messages go to the lead, who hands work to the others." },
  { value: "everyone", label: () => "Everyone", hint: "Every member answers in turn." },
  { value: "mentioned", label: () => "Only who I @mention", hint: "A message that mentions no one wakes nobody." },
  { value: "auto", label: () => "Pick automatically", hint: "A small model picks the best-fit member for each message." },
];

/** A run no person typed: another bot, a round or a goal woke this member. */
export const relayed = (meta: RoomRunMeta | undefined) => !!meta && meta.origin !== "user";

/** The muted line above a relayed turn. */
export function relayLine(meta: RoomRunMeta, name: (id: string | undefined) => string): string {
  const who = name(meta.botId);
  switch (meta.origin) {
    case "mention": return `${name(meta.fromId)} → ${who} · mentioned${meta.hop ? ` (hop ${meta.hop})` : ""}`;
    case "round": return meta.turn && meta.of ? `${who} · turn ${meta.turn} of ${meta.of}${meta.turn === meta.of && meta.of > 1 ? ", final" : ""}` : `${who} · next in this round`;
    case "goal": return meta.fromId && meta.fromId !== meta.botId ? `Goal step · ${name(meta.fromId)} → ${who}` : `Goal step · ${who}`;
    case "post": return `${name(meta.fromId)} posted here · ${who} answers`;
    default: return "";
  }
}

const PASS = /^\(pass\)\.?$/i;
/** A reply's visible text: no goal control block, nothing for a pass. */
export function visibleText(text: string): string {
  const stripped = text.replace(GOAL_BLOCK, "").trimEnd();
  return PASS.test(stripped.trim()) ? "" : stripped;
}
export const passed = (text: string) => PASS.test(text.replace(GOAL_BLOCK, "").trim());

/** A draft in goal mode starts with the goal command. */
export const GOAL_PREFIX = "/goal ";
export const isGoalDraft = (value: string) => /^\/goal(?:\s|$)/i.test(value);
export function toggleGoal(value: string): string {
  return isGoalDraft(value) ? value.replace(/^\/goal\s*/i, "") : `${GOAL_PREFIX}${value.replace(/^\s+/, "")}`;
}

/** Status words for a goal run's card. */
export const goalStatusText: Record<GoalRun["status"], string> = {
  working: "Working", completed: "Completed", "needs-input": "Needs your input", blocked: "Blocked",
  "limit-reached": "Paused at the turn limit", stopped: "Stopped", failed: "Failed",
};

/** A bot's mention spellings: its name and its agent name. */
export const aliases = (bot: CrewBot) => [crewAgentName(bot)];

/** "12k" for a token count. */
export const tokensLabel = (tokens: number) => tokens >= 1000 ? `${Math.round(tokens / 1000)}k` : String(tokens);

/** A thread's name in menus: its title, else its first line, else "Main" for the channel's own. */
export function threadName(thread: { title: string; firstLine?: string; main?: boolean }): string {
  if (thread.title.trim()) return thread.title.trim();
  if (thread.main) return "Main";
  const line = (thread.firstLine ?? "").replace(/\s+/g, " ").trim();
  return line ? (line.length > 48 ? `${line.slice(0, 47)}…` : line) : "New thread";
}

/** Whether a channel is a bot-to-bot conversation. */
export const isDm = (channel: { extensions: Record<string, unknown> }) => (channel.extensions.rooms as { dm?: boolean } | undefined)?.dm === true;
