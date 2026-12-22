import { afterEach, describe, expect, it, vi } from "vitest";

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); vi.resetModules(); });

describe("the window's discovery state", () => {
  it("asks again on the next host event when the host was not ready, even while the window's timers are held", async () => {
    let listener: ((event: unknown) => void) | null = null;
    const view = { version: 1, showAll: true, unlocked: {}, nudges: {}, dismissedNext: [], hintsOff: true };
    const answers: Array<() => Promise<unknown>> = [() => Promise.reject(new Error("Unknown feature.")), () => Promise.resolve(view)];
    const invoke = vi.fn(() => answers.shift()!());
    vi.stubGlobal("window", { desktop: { crew: { invoke }, onEvent: (next: (event: unknown) => void) => { listener = next; return () => {}; } } });
    vi.useFakeTimers();
    const store = await import("./store.js");
    store.start();
    await vi.waitFor(() => expect(invoke).toHaveBeenCalledTimes(1));
    await Promise.resolve();
    expect(store.discoveryNow()).toBeNull();
    // No timer runs (a page holds them); the next event from the host reads the state again.
    listener!({ type: "crew-roster" });
    await vi.waitFor(() => expect(store.discoveryNow()).toEqual(view));
    expect(invoke).toHaveBeenCalledTimes(2);
  });
});
