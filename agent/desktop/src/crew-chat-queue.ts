import type { ConversationQueue } from "./crew-chat-types.js";
import type { CrewQueueItem } from "./crew-types.js";

/**
 * One conversation's waiting messages as the chat's queue list shows them, from the run scheduler's
 * queue (main sends it with every change as the `crew-queue` event). The queue waits for the person
 * (`paused`) while the scheduler keeps it stopped after Stop.
 */
export function conversationQueue(items: readonly CrewQueueItem[], conversationId: string): ConversationQueue {
  const own = items.filter((item) => item.conversationId === conversationId);
  return {
    items: own.map((item) => ({
      id: item.id, conversationId: item.conversationId, chat: item.chat, text: item.prompt, attachments: item.staged ?? [],
      ...(item.model ? { model: item.model } : {}), createdAt: item.since, reason: item.reason, botId: item.botId,
      ...(item.problem ? { problem: item.problem } : {}),
    })),
    paused: own.some((item) => item.reason === "stopped"),
  };
}
