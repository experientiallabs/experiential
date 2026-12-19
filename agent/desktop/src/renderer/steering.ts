/**
 * The one steering model of both message boxes (the classic app's and Crew's), matching the exp-code
 * CLI and Codex. While a turn runs the box stays open: Enter sends the message into the running turn
 * (the agent reads it at its next step), and a follow-up key queues it to start after the turn ends.
 * Esc with an empty box stops the turn.
 */
export type SendIntent = "send" | "steer" | "queue";

export interface KeyLike { key: string; metaKey: boolean; ctrlKey: boolean; altKey: boolean; shiftKey: boolean }

/** What the send key does: steer a running turn, queue while the turn is still starting, else send. */
export function enterIntent(working: boolean, running: boolean): SendIntent {
  return running ? "steer" : working ? "queue" : "send";
}

/**
 * Whether a key queues a follow-up instead of sending now: Tab (as in Codex), Alt+Enter (as in the
 * exp-code CLI) and Cmd/Ctrl+Enter. Only while the conversation works. When Cmd/Ctrl+Enter is the
 * person's send key (`modEnterSends`) it steers like Enter does, and Tab or Alt+Enter queue.
 */
export function queuesFollowUp(event: KeyLike, working: boolean, modEnterSends = false): boolean {
  if (!working) return false;
  const mod = event.metaKey || event.ctrlKey;
  if (event.key === "Tab") return !event.shiftKey && !mod && !event.altKey;
  if (event.key !== "Enter" || event.shiftKey) return false;
  return event.altKey || (mod && !modEnterSends);
}
