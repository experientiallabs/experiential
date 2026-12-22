import { afterEach, describe, expect, it } from "vitest";
import type { RunEvent } from "../../../../src/runner/protocol.js";
import type { CrewBot, CrewRoster } from "../../shared.js";
import { unusedContext } from "./context.fixture.js";
import { discovery, discoveryMode, hasReplyText, unlockKinds, discoveryOf, emptyDiscovery, resetDiscoveryForTests, unlocksFromEvents, unlocksFromRoster, withUnlocked, type DiscoveryView } from "./discovery.js";
import type { CrewFeatureContext } from "./types.js";

const at = (n: number) => ({ seq: n, ts: n });
const bot = (id: string, archivedAt?: string) => ({ id, archivedAt }) as unknown as CrewBot;

function harness(bots: CrewBot[] = [], saved: unknown = null) {
  const files = new Map<string, unknown>(saved ? [["discovery.json", saved]] : []);
  const emitted: unknown[] = [];
  const roster = { version: 3, bots, channels: [] } as unknown as CrewRoster;
  const ctx = { ...unusedContext(), id: "discovery", dataDir: "/tmp/d",
    readJson: async <T,>(file: string, fallback: T) => (files.has(file) ? files.get(file) : fallback) as T,
    writeJson: async (file: string, value: unknown) => { files.set(file, JSON.parse(JSON.stringify(value))); },
    roster: () => roster, chatFor: () => null, setExtension: async () => {}, emit: (_name: string, payload: unknown) => emitted.push(payload), send: async () => { throw new Error("no"); },
  } as unknown as CrewFeatureContext;
  const handlers = discovery.handlers as unknown as Record<string, (ctx: CrewFeatureContext, ...rest: unknown[]) => Promise<DiscoveryView>>;
  const call = (name: string, ...args: unknown[]) => handlers[name]!(ctx, ...args);
  return { ctx, files, emitted, roster, call };
}

afterEach(() => { resetDiscoveryForTests(); delete process.env.EXP_CODE_DESKTOP_DISCOVERY; delete process.env.EXP_CODE_DESKTOP_ONBOARDING; });

describe("discovery state", () => {
  it("reads a saved file field by field and drops what it does not know", () => {
    expect(discoveryOf(null)).toBeNull();
    expect(discoveryOf({ version: 2 })).toBeNull();
    const read = discoveryOf({ version: 1, showAll: "yes", unlocked: { board: "2026-12-01T00:00:00.000Z", nope: "2026-12-01T00:00:00.000Z", files: "soon" },
      nudges: { call: { shown: "2026-12-01T00:00:00.000Z", closed: 3 }, other: { shown: "2026-12-01T00:00:00.000Z" }, queue: { closed: "2026-12-01T00:00:00.000Z" } },
      dismissedNext: ["channel", "channel", "nope"] });
    expect(read).toEqual({ version: 1, showAll: false, unlocked: { board: "2026-12-01T00:00:00.000Z" }, nudges: { call: { shown: "2026-12-01T00:00:00.000Z" } }, dismissedNext: ["channel"] });
  });

  it("shows everything when onboarding is off, unless discovery is asked for", () => {
    expect(discoveryMode({})).toBe("staged");
    expect(discoveryMode({ EXP_CODE_DESKTOP_ONBOARDING: "off" })).toBe("all");
    expect(discoveryMode({ EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_DISCOVERY: "on" })).toBe("staged");
    expect(discoveryMode({ EXP_CODE_DESKTOP_DISCOVERY: "all" })).toBe("all");
  });

  it("unlocks from what a run did: files, cards, automations, a failure", () => {
    const events: RunEvent[] = [
      { ...at(1), type: "tool_end", id: "a", name: "write", isError: false, output: "", durationMs: 1 },
      { ...at(2), type: "tool_end", id: "b", name: "board_add_card", isError: true, output: "", durationMs: 1 },
      { ...at(3), type: "tool_end", id: "c", name: "trigger", isError: false, output: "", durationMs: 1 },
      { ...at(4), type: "text", delta: "Done." },
      { ...at(5), type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 1 },
    ];
    expect(unlocksFromEvents(events).sort()).toEqual(["automations", "files"]);
    expect(unlocksFromEvents([{ ...at(1), type: "run_end", status: "error", turns: 0, costUsd: 0, durationMs: 1 }])).toEqual(["problems"]);
    expect(hasReplyText(events)).toBe(true);
    expect(hasReplyText([{ ...at(1), type: "text", delta: "  " }])).toBe(false);
  });

  it("opens channels at two active bots and departments at five", () => {
    expect(unlocksFromRoster({ bots: [bot("a")], channels: [] })).toEqual([]);
    expect(unlocksFromRoster({ bots: [bot("a"), bot("b", "2026-01-01")], channels: [] })).toEqual([]);
    expect(unlocksFromRoster({ bots: [bot("a"), bot("b")], channels: [] })).toEqual(["channels"]);
    expect(unlocksFromRoster({ bots: ["a", "b", "c", "d", "e"].map((id) => bot(id)), channels: [] })).toEqual(["channels", "departments"]);
  });

  it("reads setup's and import's kinds", () => {
    expect(unlockKinds(["bots"])).toEqual([]);
    expect(unlockKinds(["bots", "channels", "automations", "memory", "skills", "connectors"])).toEqual(["channels", "automations", "memory", "skills", "connectors"]);
    expect(unlockKinds("board")).toEqual(["board"]);
    expect(() => unlockKinds(["teams"])).toThrow("Unknown feature.");
  });

  it("keeps the first time a surface was reached", () => {
    const first = withUnlocked(emptyDiscovery(false), ["files"], "2026-12-01T00:00:00.000Z");
    expect(first.changed).toBe(true);
    expect(withUnlocked(first.state, ["files"], "2026-12-02T00:00:00.000Z")).toEqual({ state: first.state, changed: false });
  });
});

describe("discovery feature", () => {
  it("starts a new profile staged and an existing one with everything shown", async () => {
    const fresh = harness();
    await discovery.onReady!(fresh.ctx);
    expect(fresh.files.get("discovery.json")).toMatchObject({ version: 1, showAll: false });
    resetDiscoveryForTests();
    const existing = harness([bot("a")]);
    await discovery.onReady!(existing.ctx);
    expect(existing.files.get("discovery.json")).toMatchObject({ showAll: true });
  });

  it("unlocks, marks hints once, resets tips and keeps unlocks", async () => {
    const { call, files, emitted } = harness();
    expect((await call("unlock", "board")).unlocked.board).toBeTruthy();
    await expect(call("unlock", "nope")).rejects.toThrow();
    // Setup and import pass what they created; "bots" always shows and opens nothing by itself.
    const seam = await call("unlock", ["bots", "channels"]);
    expect(seam.unlocked.channels).toBeTruthy();
    expect(Object.keys(seam.unlocked)).not.toContain("bots");
    await expect(call("unlock", ["bots", "nope"])).rejects.toThrow();
    await expect(call("unlock", [])).rejects.toThrow();
    const shown = await call("nudge", "call", "shown");
    const again = await call("nudge", "call", "shown");
    expect(again.nudges.call!.shown).toBe(shown.nudges.call!.shown);
    expect((await call("nudge", "call", "closed")).nudges.call!.closed).toBeTruthy();
    expect((await call("dismissNext", "channel")).dismissedNext).toEqual(["channel"]);
    const reset = await call("resetTips");
    expect(reset.nudges).toEqual({});
    expect(reset.dismissedNext).toEqual([]);
    expect(reset.unlocked.board).toBeTruthy();
    expect(files.get("discovery.json")).toMatchObject({ unlocked: { board: expect.any(String) } });
    expect(emitted.length).toBeGreaterThan(0);
  });

  it("reports everything shown when onboarding is off, without saving it", async () => {
    process.env.EXP_CODE_DESKTOP_ONBOARDING = "off";
    const { call, files } = harness();
    const view = await call("state");
    expect(view).toMatchObject({ showAll: true, hintsOff: true });
    expect(files.get("discovery.json")).toBeUndefined();
  });

  it("unlocks channels from the roster when the window reads the state", async () => {
    const { call } = harness([bot("a"), bot("b")], { version: 1, showAll: false, unlocked: {}, nudges: {}, dismissedNext: [] });
    expect((await call("state")).unlocked.channels).toBeTruthy();
  });

  it("opens the first-reply surfaces when a run that said something completes, across batches", async () => {
    const { ctx, call } = harness();
    const run = { runId: "r1" } as never;
    await discovery.onRunEvents!(run, [{ ...at(1), type: "text", delta: "Hi" }], ctx);
    expect((await call("state")).unlocked["first-reply"]).toBeUndefined();
    await discovery.onRunEnd!({ runId: "r1", status: "complete" } as never, ctx);
    expect((await call("state")).unlocked["first-reply"]).toBeTruthy();
    resetDiscoveryForTests();
    const quiet = harness();
    await discovery.onRunEnd!({ runId: "r2", status: "complete" } as never, quiet.ctx);
    await discovery.onRunEvents!({ runId: "r3" } as never, [{ ...at(1), type: "text", delta: "Hi" }], quiet.ctx);
    await discovery.onRunEnd!({ runId: "r3", status: "aborted" } as never, quiet.ctx);
    expect((await quiet.call("state")).unlocked["first-reply"]).toBeUndefined();
  });

  it("unlocks from a run's events", async () => {
    const { ctx, call } = harness();
    await discovery.onRunEvents!({} as never, [{ ...at(1), type: "files", files: [{ path: "a.md" } as never] }], ctx);
    expect((await call("state")).unlocked.files).toBeTruthy();
  });
});
