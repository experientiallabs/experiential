import { afterEach, describe, expect, it, vi } from "vitest";
import { goBack, goForward, historyNow, pageShown, resetHistory, visitChat, willOpenPage } from "./history.js";

afterEach(() => { resetHistory(); vi.useRealTimers(); });
const A = { kind: "bot" as const, id: "a" }, B = { kind: "bot" as const, id: "b" };

describe("view history", () => {
  it("steps back and forward through chats and pages, and records nothing while it moves", () => {
    vi.useFakeTimers();
    const opened: unknown[] = [];
    const open = (chat: unknown) => { opened.push(chat); visitChat(chat as typeof A); };
    visitChat(A); visitChat(B);
    const reopen = vi.fn(), close = vi.fn();
    willOpenPage(reopen);
    pageShown("Automations", close);
    expect(historyNow().index).toBe(2);
    expect(goBack(open)).toBe(true);
    expect(close).toHaveBeenCalled();
    expect(opened).toEqual([B]);
    expect(goBack(open)).toBe(true);
    expect(goBack(open)).toBe(false);
    expect(goForward(open)).toBe(true);
    expect(opened).toEqual([B, A, B]);
    expect(goForward(open)).toBe(true);
    expect(reopen).toHaveBeenCalledTimes(1);
    pageShown("Automations", vi.fn());
    expect(historyNow().entries).toHaveLength(3);
  });
  it("does not keep the window's empty first moment", () => {
    visitChat(null); visitChat(A);
    expect(historyNow()).toMatchObject({ index: 0, entries: [{ kind: "chat", chat: A }] });
  });
  it("skips a page it cannot open again, and a new visit drops what was ahead", () => {
    const open = (chat: unknown) => visitChat(chat as typeof A);
    visitChat(A);
    pageShown("Board", vi.fn());
    visitChat(B);
    expect(goBack(open)).toBe(true);
    expect(historyNow().index).toBe(0);
    visitChat(B);
    expect(historyNow().entries.map((entry) => entry.kind)).toEqual(["chat", "chat"]);
  });
});
