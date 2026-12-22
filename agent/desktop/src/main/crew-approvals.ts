import type { CrewBot } from "../shared.js";
import { parseToolSettings, TOOLS_FEATURE_ID } from "../crew-tools.js";
import { highestLevel, mergedAllowlist } from "./crew-roster.js";
import type { ApprovalOwner, ToolApprovals } from "./tool-approvals.js";

/** The roster calls the approval model needs. */
export interface ApprovalRoster {
  approver(conversationId: string): CrewBot | null;
  bot(id: string): CrewBot;
  roster(): { bots: CrewBot[] };
  patchBot(id: string, patch: unknown): Promise<CrewBot>;
}

/**
 * Makes each Crew bot's `settings.approval` the one approval level and allowlist of its chats, threads
 * and channel turns, and moves each bot main conversation's old per-chat values into it once.
 */
export async function installBotApprovals(approvals: ToolApprovals, crew: ApprovalRoster): Promise<void> {
  approvals.owner = (conversationId) => {
    const bot = crew.approver(conversationId);
    return bot ? ownerOf(crew, bot) : null;
  };
  for (const bot of crew.roster().bots) {
    const own = await approvals.takeChat(bot.conversationId);
    if (!own) continue;
    const level = highestLevel([bot.settings.approval.level, own.level]);
    const allowlist = mergedAllowlist(bot.settings.approval.allowlist, own.allowlist);
    if (level !== bot.settings.approval.level || allowlist.length !== bot.settings.approval.allowlist.length) {
      await crew.patchBot(bot.id, { settings: { approval: { level, allowlist } } });
    }
  }
}

function ownerOf(crew: ApprovalRoster, bot: CrewBot): ApprovalOwner {
  return {
    id: bot.id, name: bot.name, level: bot.settings.approval.level, allowlist: bot.settings.approval.allowlist, sendWithoutAsking: sendsWithoutAsking(bot),
    save: async (change) => {
      const current = crew.bot(bot.id).settings.approval;
      await crew.patchBot(bot.id, { settings: { approval: { ...current, ...change } } });
    },
  };
}

/** Whether the person let this bot send on their behalf without asking (Tools tab); a damaged setting asks. */
function sendsWithoutAsking(bot: CrewBot): boolean {
  try { return parseToolSettings(bot.extensions[TOOLS_FEATURE_ID]).sendWithoutAsking === true; } catch { return false; }
}
