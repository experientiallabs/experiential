import type { CrewBot, CrewChat, CrewRoster, Turn } from "../../shared.js";

/** Every conversation a chat covers: a bot's thread, or all of a bot's conversations, or a channel's. */
export function chatConversations(roster: CrewRoster, chat: CrewChat | null): string[] {
  if (!chat) return [];
  if (chat.kind === "channel") {
    const channel = roster.channels.find((entry) => entry.id === chat.id);
    return channel ? [channel.conversationId] : [];
  }
  const bot = roster.bots.find((entry) => entry.id === chat.id);
  if (!bot) return [];
  return chat.thread ? [chat.thread] : [bot.conversationId, ...bot.threads];
}

/** The conversation a chat opens. */
export function openConversation(roster: CrewRoster, chat: CrewChat | null): string | null {
  if (!chat) return null;
  if (chat.kind === "bot") {
    const bot = roster.bots.find((entry) => entry.id === chat.id);
    if (!bot) return null;
    return chat.thread && (chat.thread === bot.conversationId || bot.threads.includes(chat.thread)) ? chat.thread : bot.conversationId;
  }
  // A channel's thread (kept by the rooms feature) opens that thread.
  const channel = roster.channels.find((entry) => entry.id === chat.id);
  return channel ? chat.thread ?? channel.conversationId : null;
}

const pathOf = (args: Record<string, unknown>) => typeof args.path === "string" ? args.path.split("/").at(-1) : undefined;

/** A tool call in plain words: what the bot is doing. */
export function describeTool(name: string, args: Record<string, unknown> = {}): string {
  switch (name) {
    case "bash": return "Running a command";
    case "read": return pathOf(args) ? `Reading ${pathOf(args)}` : "Reading files";
    case "write": case "edit": return pathOf(args) ? `Editing ${pathOf(args)}` : "Editing files";
    case "web_search": return "Searching the web";
    case "web_fetch": return "Reading a web page";
    case "subagent": return "Handing work to teammates";
    case "todo_write": return "Planning";
    case "ask_user": return "Asking you a question";
    default: return `Using ${name.replace(/_/g, " ")}`;
  }
}

/** What a running turn is doing now, from its latest events. */
export function workingStep(turn: Turn | undefined): string {
  if (!turn) return "Working";
  const open = new Map<string, { name: string; args: Record<string, unknown> }>();
  let last: "text" | "thinking" | null = null;
  for (const event of turn.events) {
    if (event.type === "tool_start") { open.set(event.id, { name: event.name, args: event.args }); last = null; }
    else if (event.type === "tool_end") open.delete(event.id);
    else if (event.type === "text") last = "text";
    else if (event.type === "thinking") last = "thinking";
  }
  const tool = [...open.values()].at(-1);
  if (tool) return describeTool(tool.name, tool.args);
  return last === "text" ? "Writing a reply" : last === "thinking" ? "Thinking" : "Working";
}

/** The last turn ended with an error. */
export function lastTurnFailed(turns: readonly Turn[]): boolean {
  const end = turns.at(-1)?.events.findLast((event) => event.type === "run_end");
  return end?.type === "run_end" && end.status === "error";
}

/** Bots in sidebar order that a number shortcut or next/previous can reach. */
export function reachableBots(roster: CrewRoster): CrewBot[] {
  return roster.bots.filter((bot) => bot.archivedAt === null && !bot.hidden);
}
