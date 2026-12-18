import { randomUUID } from "node:crypto";
import { readFile, rm } from "node:fs/promises";
import type { ConversationQueue } from "../../../crew-chat-types.js";
import type { CrewQueueItem, CrewRoster } from "../../../shared.js";
import type { CrewRuns } from "../scheduler.js";

/**
 * Moves the chat's own per-conversation queue of an older version (`<app data>/crew/chat/queues.json`)
 * into the run scheduler's one queue, once: each message keeps its text, staged files and model, and
 * waits for the person (reason `stopped`) as the old queue did after a restart. Messages of bots or
 * channels that no longer exist are dropped. The file is removed after the scheduler saved the
 * messages; resolves to how many moved.
 */
export async function migrateChatQueues(path: string, crew: { roster(): CrewRoster }, runs: Pick<CrewRuns, "adopt">): Promise<number> {
  let saved: unknown;
  try { saved = JSON.parse(await readFile(path, "utf8")); } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return 0;
    // A damaged file held nothing usable.
    await rm(path, { force: true });
    return 0;
  }
  const roster = crew.roster();
  const items: CrewQueueItem[] = [];
  const queues = saved && typeof saved === "object" && !Array.isArray(saved) ? Object.values(saved as Record<string, ConversationQueue>) : [];
  for (const queue of queues) {
    for (const message of Array.isArray(queue?.items) ? queue.items : []) {
      const chat = message?.chat;
      const record = chat?.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : chat?.kind === "channel" ? roster.channels.find((channel) => channel.id === chat.id) : undefined;
      if (!record || typeof message.text !== "string" || typeof message.conversationId !== "string") continue;
      const botId = "leadId" in record ? record.leadId : record.id;
      // A message for a fork of the chat stays in that fork.
      const fork = message.conversationId !== (chat.thread ?? record.conversationId);
      items.push({
        id: typeof message.id === "string" ? message.id : randomUUID(), chat, conversationId: message.conversationId, botId, prompt: message.text,
        ...(Array.isArray(message.attachments) && message.attachments.length ? { staged: message.attachments } : {}),
        ...(typeof message.model === "string" && message.model ? { model: message.model } : {}), ...(fork ? { fork: true } : {}),
        reason: "stopped", since: Number.isFinite(message.createdAt) ? message.createdAt : Date.now(),
      });
    }
  }
  const moved = items.length ? await runs.adopt(items) : 0;
  await rm(path, { force: true });
  return moved;
}
