import type { CrewChat, CrewRoster } from "../../shared.js";
import { openConversation } from "./status.js";

export { Section } from "./sidebar/Section.js";
export { CrewSidebar } from "./sidebar/CrewSidebar.js";
export { ArchivedBots } from "./sidebar/ArchivedBots.js";

/** The conversation a chat opens: a bot's thread or main conversation, or a channel's. */
export function chatConversation(roster: CrewRoster, chat: CrewChat | null): string | null {
  return openConversation(roster, chat);
}
