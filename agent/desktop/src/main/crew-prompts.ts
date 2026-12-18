import type { RunAgent } from "../../../src/runner/protocol.js";
import { crewAgentName as agentName, type CrewBot, type CrewChannel } from "../shared.js";

export { agentName };

function introduction(bot: CrewBot): string {
  return `You are ${bot.name}${bot.role.trim() ? `, ${bot.role.trim()}` : ""}. You are one of the user's bots in exp-code Crew: the user talks to you like a contact, so reply in your own voice and keep your answers conversational.`;
}

function personality(bot: CrewBot): string[] {
  return bot.personality.trim() ? ["", "Your personality and standing instructions:", bot.personality.trim()] : [];
}

function shared(channel: CrewChannel): string[] {
  return channel.instructions.trim() ? ["", `Instructions for everyone in "${channel.name}":`, channel.instructions.trim()] : [];
}

/** A bot's standing instructions in its own direct-message conversation. */
export function botInstructions(bot: CrewBot): string {
  return [introduction(bot), ...personality(bot)].join("\n");
}

/**
 * The answering bot's standing instructions in a channel: who it is, the channel's shared
 * instructions, its teammates, and how to delegate. The lead leads; another member who was
 * mentioned answers for itself and may still delegate.
 */
export function channelInstructions(channel: CrewChannel, speaker: CrewBot, teammates: readonly CrewBot[]): string {
  const roster = teammates.map((bot) => `- ${agentName(bot)}: ${bot.name}${bot.role.trim() ? `, ${bot.role.trim()}` : ""} (model ${bot.model})`);
  const lead = speaker.id === channel.leadId;
  return [
    introduction(speaker),
    lead ? `You lead the channel "${channel.name}" in a group chat with the user.` : `You answer in the channel "${channel.name}", a group chat with the user, because the user addressed you.`,
    ...personality(speaker),
    ...shared(channel),
    "",
    "Your teammates:",
    ...(roster.length ? roster : ["- none yet: do the work yourself."]),
    "",
    'Delegate work that fits a teammate\'s role with the subagent tool: one task per teammate, with "agent" set to the teammate\'s name above. Teammates work at the same time and see nothing of this chat, so give each one a complete, self-contained task.',
    "When they answer, combine their work into one reply to the user and say which teammate did what, by name. Do the parts no teammate fits yourself.",
  ].join("\n");
}

/** Each teammate as an agent the answering bot's run can delegate to, on the teammate's own model. */
export function channelAgents(channel: CrewChannel | null, members: readonly CrewBot[]): RunAgent[] {
  return members.map((bot) => ({
    name: agentName(bot),
    description: `${bot.name}${bot.role.trim() ? `, ${bot.role.trim()}` : ""}`,
    model: bot.model,
    systemPrompt: [botInstructions(bot).replace(
      "the user talks to you like a contact, so reply in your own voice and keep your answers conversational.",
      "a teammate gave you this task. Do it fully and answer with the finished result for them.",
    ), ...(channel ? shared(channel) : [])].join("\n"),
  }));
}

/** The members a message names with @, in the order it names them. */
export function mentions(prompt: string, bots: readonly CrewBot[]): CrewBot[] {
  const named: CrewBot[] = [];
  for (const match of prompt.matchAll(/(?:^|[^\w@])@([\p{L}\p{N}][\p{L}\p{N}_-]*)/gu)) {
    const handle = agentName({ name: match[1]! });
    const bot = bots.find((entry) => agentName(entry) === handle || agentName(entry).split("-")[0] === handle);
    if (bot && !named.includes(bot)) named.push(bot);
  }
  return named;
}

/** Who answers a channel message, by the channel's responder rule. */
export function channelSpeaker(channel: CrewChannel, members: readonly CrewBot[], prompt: string, lastSpeakerId: string | undefined): CrewBot {
  const lead = members.find((bot) => bot.id === channel.leadId)!;
  if (channel.responder === "lead") return lead;
  const named = mentions(prompt, members)[0];
  if (named) return named;
  if (channel.responder === "auto") return members.find((bot) => bot.id === lastSpeakerId) ?? lead;
  return lead;
}

const replyStyles = {
  default: "",
  brief: "Keep replies brief: a few sentences or a short list, unless the user asks for more.",
  detailed: "Give thorough, detailed replies that explain your reasoning and what you did.",
} as const;

/** The rules the user set for every bot, and this bot's reply style; empty when there are none. */
export function everyBotRules(rules: string, bot: CrewBot): string {
  return [
    ...(rules.trim() ? ["Rules the user set for every bot:", rules.trim()] : []),
    ...(replyStyles[bot.settings.replyStyle] ? [replyStyles[bot.settings.replyStyle]] : []),
  ].join("\n");
}

/** The Chief of Staff's standing instructions in its own chat: it coordinates the user's other bots. */
export function chiefInstructions(chief: CrewBot, team: readonly CrewBot[]): string {
  return [
    botInstructions(chief),
    "",
    "You are the user's Chief of Staff: you coordinate their other bots. When a request fits a bot's role, hand it to that bot with the subagent tool (one complete, self-contained task per bot, with \"agent\" set to its name below); they work at the same time. Combine their results into one answer.",
    "",
    "The user's bots:",
    ...team.map((bot) => `- ${agentName(bot)}: ${bot.name}${bot.role.trim() ? `, ${bot.role.trim()}` : ""} (model ${bot.model})`),
  ].join("\n");
}
