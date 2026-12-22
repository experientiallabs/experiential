import { crewAgentName, type CrewBot, type CrewChannel, type CrewResponder } from "../../../../shared.js";
import { GOAL_BLOCK, type GoalRun, type RoomRunMeta, type RoomState } from "../../../../crew-rooms.js";
import { t } from "../../locales/use-locale.js";

/** A channel's members, lead first. */
export function channelMembers(channel: CrewChannel, bots: readonly CrewBot[]): CrewBot[] {
  return [channel.leadId, ...channel.memberIds].flatMap((id) => bots.filter((bot) => bot.id === id));
}

export type FaceState = "working" | "queued" | "held" | "elsewhere" | undefined;
export interface Face { bot: CrewBot; state: FaceState; title: string }

/** Members as header faces: the one answering first, then those queued in this round, then held, then the rest. */
/** `elsewhere`: members working in another chat now (their own, or another channel). */
export function faces(members: readonly CrewBot[], room: RoomState | null, elsewhere: ReadonlySet<string> = new Set()): Face[] {
  const held = new Set(room?.settings.holds ?? []);
  const waiting = room?.waiting ?? [];
  const rank = (bot: CrewBot) => bot.id === room?.current ? 0 : waiting.includes(bot.id) ? 1 + waiting.indexOf(bot.id) / 100 : held.has(bot.id) ? 2 : 3;
  return [...members].map((bot, index) => ({ bot, index })).sort((a, b) => rank(a.bot) - rank(b.bot) || a.index - b.index).map(({ bot }) => {
    if (bot.id === room?.current) return { bot, state: "working", title: t("teams.rooms.faceWorking", { name: bot.name }) };
    if (waiting.includes(bot.id)) return { bot, state: "queued", title: t("teams.rooms.faceQueued", { name: bot.name, position: waiting.indexOf(bot.id) + 1, total: waiting.length }) };
    if (held.has(bot.id)) return { bot, state: "held", title: t("teams.rooms.faceHeld", { name: bot.name }) };
    if (elsewhere.has(bot.id)) return { bot, state: "elsewhere", title: t("teams.rooms.faceElsewhere", { name: bot.name }) };
    return { bot, state: undefined, title: bot.name };
  });
}

/** The message box's placeholder for a channel, by who answers. */
export function placeholder(channel: CrewChannel, lead: CrewBot | undefined): string {
  if ((channel.extensions.rooms as { dm?: boolean } | undefined)?.dm) return t("teams.rooms.placeholder.dm");
  switch (channel.responder) {
    case "everyone": return t("teams.rooms.placeholder.everyone");
    case "mentioned": return t("teams.rooms.placeholder.mentioned");
    case "auto": return t("teams.rooms.placeholder.auto");
    default: return t("teams.rooms.placeholder.lead", { name: lead?.name ?? t("crew.app.theLead") });
  }
}

export const responderOptions: { value: CrewResponder; label: (lead: string) => string; hint: string }[] = [
  { value: "lead", label: (lead) => t("teams.rooms.responder.lead", { name: lead }), get hint() { return t("teams.rooms.responder.leadHint"); } },
  { value: "everyone", label: () => t("crew.editor.responder.everyone"), get hint() { return t("teams.rooms.responder.everyoneHint"); } },
  { value: "mentioned", label: () => t("crew.editor.responder.mentioned"), get hint() { return t("teams.rooms.responder.mentionedHint"); } },
  { value: "auto", label: () => t("crew.editor.responder.auto"), get hint() { return t("teams.rooms.responder.autoHint"); } },
];

/** Who answers a channel, as its Room row's value in the settings list: "Lead: Nova", or the mode's short name. */
export function responderSummary(channel: CrewChannel, bots: readonly CrewBot[]): string | undefined {
  const option = responderOptions.find((entry) => entry.value === channel.responder);
  const lead = bots.find((bot) => bot.id === channel.leadId)?.name ?? t("teams.room.theLead");
  return option?.label(lead);
}

/** A run no person typed: another bot, a round or a goal woke this member. */
export const relayed = (meta: RoomRunMeta | undefined) => !!meta && meta.origin !== "user";

/** The muted line above a relayed turn. */
export function relayLine(meta: RoomRunMeta, name: (id: string | undefined) => string): string {
  const who = name(meta.botId);
  switch (meta.origin) {
    case "mention": return t("teams.rooms.relay.asked", { from: name(meta.fromId), to: who });
    case "round": return meta.turn && meta.of ? t(meta.turn === meta.of && meta.of > 1 ? "teams.rooms.relay.roundFinal" : "teams.rooms.relay.round", { name: who, turn: meta.turn, total: meta.of }) : t("teams.rooms.relay.roundNext", { name: who });
    case "goal": return meta.fromId && meta.fromId !== meta.botId ? t("teams.rooms.relay.goalFrom", { from: name(meta.fromId), to: who }) : t("teams.rooms.relay.goal", { name: who });
    case "post": return t("teams.rooms.relay.post", { from: name(meta.fromId), to: who });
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

/** Status words for a goal run's card. */
export const goalStatusText: Record<GoalRun["status"], string> = {
  get working() { return t("run.running"); }, get completed() { return t("teams.rooms.goal.completed"); }, get "needs-input"() { return t("teams.rooms.goal.needsInput"); },
  get blocked() { return t("teams.rooms.goal.blocked"); }, get "limit-reached"() { return t("teams.rooms.goal.limit"); }, get stopped() { return t("run.aborted"); },
  get failed() { return t("teams.map.failed"); },
};

/** A bot's mention spellings: its name and its agent name. */
export const aliases = (bot: CrewBot) => [crewAgentName(bot)];

/** "12k" for a token count. */
export const tokensLabel = (tokens: number) => tokens >= 1000 ? `${Math.round(tokens / 1000)}k` : String(tokens);

/** A thread's name in menus: its title, else its first line, else "Main" for the channel's own. */
export function threadName(thread: { title: string; firstLine?: string; main?: boolean }): string {
  if (thread.title.trim()) return thread.title.trim();
  if (thread.main) return t("teams.rooms.main");
  const line = (thread.firstLine ?? "").replace(/\s+/g, " ").trim();
  return line ? (line.length > 48 ? `${line.slice(0, 47)}…` : line) : t("teams.rooms.newThread");
}

/** Whether a channel is a bot-to-bot conversation. */
export const isDm = (channel: { extensions: Record<string, unknown> }) => (channel.extensions.rooms as { dm?: boolean } | undefined)?.dm === true;
/** A channel's one-line description (Room settings), or "" without one. */
export const description = (channel: { extensions: Record<string, unknown> }) => {
  const value = (channel.extensions.rooms as { description?: unknown } | undefined)?.description;
  return typeof value === "string" ? value : "";
};
