import { randomBytes } from "node:crypto";

/** What a picture added to the next message points at: a spot, an area, or the whole screen. */
export type PointKind = "spot" | "area" | "screen";
/** One picture waiting to go with the next message, and the line that tells the bot about it. */
export interface PendingPoint { id: string; kind: PointKind; frameId: string; line: string }
/** At most this many pictures go with one message. */
export const MAX_POINTS = 4;

/**
 * Screen pictures added to the next message of each chat (Point and ask > Add to message). They go
 * with the next run that starts in the chat, as a note to the bot naming each picture.
 */
export class PendingPoints {
  private readonly pending = new Map<string, PendingPoint[]>();
  list(conversationId: string): PendingPoint[] { return [...this.pending.get(conversationId) ?? []]; }
  add(conversationId: string, point: Omit<PendingPoint, "id">): PendingPoint[] {
    const list = this.pending.get(conversationId) ?? [];
    if (list.length >= MAX_POINTS) throw new Error(`Add at most ${MAX_POINTS} pictures to one message.`);
    this.pending.set(conversationId, [...list, { ...point, id: randomBytes(4).toString("hex") }]);
    return this.list(conversationId);
  }
  remove(conversationId: string, id: string): PendingPoint[] {
    const list = (this.pending.get(conversationId) ?? []).filter((point) => point.id !== id);
    if (list.length) this.pending.set(conversationId, list); else this.pending.delete(conversationId);
    return this.list(conversationId);
  }
  /** The note for a run of this chat, without taking the pictures (instructions may be read more than once). */
  note(conversationId: string): string | undefined {
    const list = this.pending.get(conversationId);
    return list?.length ? `With this message the user pointed at ${list.length === 1 ? "one picture" : `${list.length} pictures`} of their screen:\n${list.map((point) => `- ${point.line}`).join("\n")}\nSee them with computer_view_frame.` : undefined;
  }
  /** The run started: the pictures went with it. True when there were any. */
  sent(conversationId: string): boolean { return this.pending.delete(conversationId); }
}
