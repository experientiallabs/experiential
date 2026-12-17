import type { RunAgent } from "../../../src/runner/protocol.js";
import { crewAgentName as agentName, type CrewBot, type CrewTeam } from "../shared.js";

export { agentName };

function introduction(bot: CrewBot): string {
  return `You are ${bot.name}${bot.role.trim() ? `, ${bot.role.trim()}` : ""}. You are one of the user's bots in exp-code Crew: the user talks to you like a contact, so reply in your own voice and keep your answers conversational.`;
}

function personality(bot: CrewBot): string[] {
  return bot.personality.trim() ? ["", "Your personality and standing instructions:", bot.personality.trim()] : [];
}

/** A bot's standing instructions in its own direct-message conversation. */
export function botInstructions(bot: CrewBot): string {
  return [introduction(bot), ...personality(bot)].join("\n");
}

/** The lead's standing instructions in a team chat: who it is, its teammates, and how to delegate. */
export function teamInstructions(team: CrewTeam, lead: CrewBot, members: readonly CrewBot[]): string {
  const roster = members.map((bot) => `- ${agentName(bot)}: ${bot.name}${bot.role.trim() ? `, ${bot.role.trim()}` : ""} (model ${bot.model})`);
  return [
    introduction(lead),
    `You lead the team "${team.name}" in a group chat with the user.`,
    ...personality(lead),
    "",
    "Your teammates:",
    ...(roster.length ? roster : ["- none yet: do the work yourself."]),
    "",
    'Delegate work that fits a teammate\'s role with the subagent tool: one task per teammate, with "agent" set to the teammate\'s name above. Teammates work at the same time and see nothing of this chat, so give each one a complete, self-contained task.',
    "When they answer, combine their work into one reply to the user and say which teammate did what, by name. Do the parts no teammate fits yourself.",
  ].join("\n");
}

/** Each teammate as an agent the lead's run can delegate to, on the teammate's own model. */
export function teamAgents(members: readonly CrewBot[]): RunAgent[] {
  return members.map((bot) => ({
    name: agentName(bot),
    description: `${bot.name}${bot.role.trim() ? `, ${bot.role.trim()}` : ""}`,
    model: bot.model,
    systemPrompt: botInstructions(bot).replace(
      "the user talks to you like a contact, so reply in your own voice and keep your answers conversational.",
      "your team lead gave you this task. Do it fully and answer with the finished result for the lead.",
    ),
  }));
}
