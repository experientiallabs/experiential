import { describe, expect, it, vi } from "vitest";
import { ComputerControl, STOPPED } from "./control.js";

const meta = (conversationId: string, action = "Click") => ({ conversationId, botId: `bot-${conversationId}`, botName: `Bot ${conversationId}`, action });
const deferred = () => { let resolve!: () => void; const promise = new Promise<void>((done) => { resolve = done; }); return { promise, resolve }; };
const tick = () => new Promise((resolve) => setTimeout(resolve, 5));

describe("ComputerControl", () => {
  it("runs one action at a time across chats", async () => {
    const control = new ComputerControl();
    const gate = deferred();
    const order: string[] = [];
    const first = control.run(meta("a"), new AbortController().signal, async () => { order.push("a start"); await gate.promise; order.push("a end"); });
    const second = control.run(meta("b"), new AbortController().signal, async () => { order.push("b"); });
    await tick();
    expect(control.state().busy?.conversationId).toBe("a");
    expect(control.state().waiting.map((entry) => entry.conversationId)).toEqual(["b"]);
    gate.resolve();
    await Promise.all([first, second]);
    expect(order).toEqual(["a start", "a end", "b"]);
    expect(control.recentActivity().map((entry) => entry.outcome)).toEqual(["done", "done"]);
  });

  it("holds actions while the user has the screen, then tells the bot to look again", async () => {
    const changes = vi.fn();
    const control = new ComputerControl(changes);
    control.take();
    const action = vi.fn(async () => "clicked");
    const click = control.run(meta("a"), new AbortController().signal, action);
    const look = control.run(meta("a", "Screenshot"), new AbortController().signal, async () => "picture", true);
    await tick();
    expect(action).not.toHaveBeenCalled();
    expect(control.state()).toMatchObject({ taken: true, busy: null });
    control.handBack();
    expect(await click).toEqual({ paused: true });
    expect(await look).toEqual({ ok: "picture" });
    expect(action).not.toHaveBeenCalled();
    expect(changes).toHaveBeenCalled();
    expect(control.recentActivity().map((entry) => entry.outcome)).toContain("paused");
  });

  it("the stop switch aborts running and waiting actions and hand-offs", async () => {
    const control = new ComputerControl();
    const running = control.run(meta("a"), new AbortController().signal, (signal) => new Promise((_, reject) => signal.addEventListener("abort", () => reject(new Error("aborted")))));
    const waiting = control.run(meta("b"), new AbortController().signal, async () => "never");
    const handOff = control.handOff({ conversationId: "c", botId: "bot-c", botName: "C", reason: "Sign in" }, new AbortController().signal);
    await tick();
    expect(control.activeConversations().sort()).toEqual(["a", "b", "c"]);
    expect(control.stopAll().sort()).toEqual(["a", "b", "c"]);
    await expect(running).rejects.toThrow(STOPPED);
    await expect(waiting).rejects.toThrow(STOPPED);
    await expect(handOff).rejects.toThrow(STOPPED);
    expect(control.state()).toMatchObject({ busy: null, waiting: [], handOffs: [] });
    expect(control.recentActivity().map((entry) => entry.outcome)).toEqual(["stopped", "stopped"]);
  });

  it("records failures with their message, and a hand-off resolves by the user's answer", async () => {
    const logged = vi.fn();
    const control = new ComputerControl(undefined, logged);
    await expect(control.run(meta("a"), new AbortController().signal, async () => { throw new Error("macOS refused"); })).rejects.toThrow("macOS refused");
    expect(control.recentActivity()[0]).toMatchObject({ outcome: "failed", detail: "macOS refused" });
    expect(logged).toHaveBeenCalled();
    const done = control.handOff({ conversationId: "a", botId: "b", botName: "B", reason: "Enter the code" }, new AbortController().signal);
    const id = control.state().handOffs[0]!.id;
    control.take();
    control.completeHandOff(id);
    expect(await done).toEqual({ done: true });
    expect(control.isTaken).toBe(false);
    const declined = control.handOff({ conversationId: "a", botId: "b", botName: "B", reason: "Approve" }, new AbortController().signal);
    control.declineHandOff(control.state().handOffs[0]!.id, "  Not my account  ");
    expect(await declined).toEqual({ done: false, note: "Not my account" });
    vi.useFakeTimers();
    const late = control.handOff({ conversationId: "a", botId: "b", botName: "B", reason: "Solve the check" }, new AbortController().signal, 60_000);
    expect(control.state().handOffs[0]!.expiresAt - control.state().handOffs[0]!.at).toBe(60_000);
    vi.advanceTimersByTime(60_000);
    expect(await late).toEqual({ done: false, expired: true });
    vi.useRealTimers();
    control.clearActivity();
    expect(control.recentActivity()).toEqual([]);
  });

  it("an aborted run's signal stops its waiting action", async () => {
    const control = new ComputerControl();
    control.take();
    const run = new AbortController();
    const click = control.run(meta("a"), run.signal, async () => "never");
    run.abort();
    await expect(click).rejects.toThrow(STOPPED);
  });
});
