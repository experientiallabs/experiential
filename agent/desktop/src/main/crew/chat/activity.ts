import type { ChatPart } from "./parts.js";

/** What the activity part needs from the app. */
export interface ActivityDeps { workingDirectory(conversationId: string): Promise<string> }

/** File snapshots before writes, putting a turn's files back, and the activity panel (`ActivityApi` in crew-chat-activity-types.ts). */
export function activityPart(_deps: ActivityDeps & { root: string }): ChatPart {
  return { handlers: {} };
}
