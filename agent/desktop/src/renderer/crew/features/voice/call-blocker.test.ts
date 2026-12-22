import { afterEach, describe, expect, it, vi } from "vitest";
import type { CrewView } from "../../slots/types.js";
import { callBlocker } from "./call-store.js";

const view = (connected: boolean) => ({ state: { connected } }) as unknown as CrewView;
function catalog(value: unknown) {
  vi.stubGlobal("window", { desktop: { crew: { invoke: async () => { if (value instanceof Error) throw value; return value; } } } });
}
const listing = (change: Record<string, unknown> = {}) => ({ speech: ["aura"], transcription: ["nova-3"], image: [], video: [], seeing: [], problem: null, ...change });

afterEach(() => vi.unstubAllGlobals());

describe("a call that cannot start", () => {
  it("says why in one line and names its one fix", async () => {
    catalog(listing());
    expect(await callBlocker(view(false), "Ada")).toEqual({ problem: "Sign in to talk to Ada.", fix: "sign-in" });
    expect(await callBlocker(view(true), "Ada")).toBeNull();
    catalog(listing({ speech: [] }));
    expect(await callBlocker(view(true), "Ada")).toEqual({ problem: "Voice isn't available on your account right now.", fix: "voice-settings" });
    catalog(listing({ transcription: [] }));
    expect(await callBlocker(view(true), "Ada")).toEqual({ problem: "Listening isn't available on your account right now.", fix: "voice-settings" });
    catalog(listing({ problem: "offline" }));
    expect(await callBlocker(view(true), "Ada")).toMatchObject({ fix: "call-again" });
    catalog(new Error("down"));
    expect(await callBlocker(view(true), "Ada")).toMatchObject({ fix: "call-again" });
  });
});
