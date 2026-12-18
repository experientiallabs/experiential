import { describe, expect, it } from "vitest";
import type { ThreadSummary } from "../../../../crew-rooms.js";
import { closedLabel, feedItems, fitsBeside, repliesLabel, rowMark } from "./feed-model.js";

const thread = (id: string, createdAt: number, patch: Partial<ThreadSummary> = {}): ThreadSummary => ({ conversationId: id, title: "", createdAt, lastAt: createdAt, pinned: false, unread: false,
  main: false, firstLine: id, startedBy: "user", replies: 0, last: [], waiting: false, ...patch });

describe("room feed", () => {
  it("lists oldest first, folds quiet closed threads and hides archived ones", () => {
    const list = [thread("c", 3, { closedAt: 9 }), thread("a", 1), thread("b", 2, { closedAt: 9 }), thread("d", 4, { archivedAt: 9 }), thread("e", 5, { closedAt: 9, unread: true })];
    expect(feedItems(list, false, false).map((item) => item.kind === "thread" ? item.thread.conversationId : `fold:${item.threads.map((entry) => entry.conversationId).join("")}`))
      .toEqual(["a", "fold:bc", "e"]);
    expect(feedItems(list, true, true).map((item) => item.kind === "thread" ? item.thread.conversationId : "fold")).toEqual(["a", "b", "c", "d", "e"]);
  });
  it("words replies, folds, marks and the side-by-side fit", () => {
    expect([repliesLabel(0), repliesLabel(1), repliesLabel(3)]).toEqual(["No replies yet", "1 reply", "3 replies"]);
    expect([closedLabel(1), closedLabel(2)]).toEqual(["1 closed thread", "2 closed threads"]);
    expect(rowMark({ waiting: true, unread: true })).toBe("waiting");
    expect(rowMark({ waiting: false, unread: true })).toBe("unread");
    expect([fitsBeside(779), fitsBeside(780)]).toEqual([false, true]);
  });
});
