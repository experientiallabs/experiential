import { mkdir, mkdtemp, rm, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import type { CrewBot, CrewRoster } from "../../../shared.js";
import { BrowserFleet, DEFAULT_SETTINGS, minuteMs, sweepLeftovers } from "./fleet.js";
import { ProfileStore } from "./profiles.js";

const bot = (id: string, name: string, extension?: unknown) => ({ id, name, conversationId: `c-${id}`, extensions: extension ? { "bot-browser": extension } : {} }) as unknown as CrewBot;

it("names each bot's browser, shares a profile's browser between its bots, and closes unused ones", async () => {
  const root = await mkdtemp(join(tmpdir(), "bb-fleet-"));
  try {
    const profiles = new ProfileStore(root, async () => null, async () => {});
    await profiles.load();
    const work = await profiles.create("Work");
    const roster = { bots: [bot("a", "Nova", { enabled: true, profile: work.id }), bot("b", "Orin", { enabled: true, profile: work.id }), bot("c", "Wren")], channels: [] } as unknown as CrewRoster;
    const settings = { ...DEFAULT_SETTINGS, idleMinutes: 1 };
    const fleet = new BrowserFleet({ dataDir: root, profiles, settings: () => settings, language: () => "en-US", roster: () => roster, env: {}, emit: () => {}, saveProcesses: async () => {} });
    expect(fleet.target("a")).toMatchObject({ title: "Browser profile: Work", sharedWith: ["Orin"], enabled: true, key: work.id });
    expect(fleet.target("c")).toMatchObject({ title: "Wren's own browser", enabled: false, key: "bot-c" });
    expect(fleet.overview().usedBy[work.id]).toEqual(["Nova", "Orin"]);
    expect(fleet.session("a")).toBe(fleet.session("b"));
    const session = fleet.session("a");
    session.status = "running";
    session.lastUsed = Date.now() - 120_000;
    const close = vi.spyOn(session, "close").mockResolvedValue();
    await fleet.sweepIdle();
    expect(close).toHaveBeenCalledWith("asleep");
    settings.idleMinutes = 0;
    close.mockClear();
    await fleet.sweepIdle();
    expect(close).not.toHaveBeenCalled();
    settings.enabled = false;
    expect(() => fleet.session("a")).toThrow(/off in Settings/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("kills a leftover browser only while its profile lock still names that pid", async () => {
  const root = await mkdtemp(join(tmpdir(), "bb-sweep-"));
  try {
    const mine = join(root, "mine");
    const reused = join(root, "reused");
    await mkdir(mine); await mkdir(reused);
    await symlink("host-4242", join(mine, "SingletonLock"));
    await symlink("host-777", join(reused, "SingletonLock"));
    const kill = vi.fn();
    expect(await sweepLeftovers([{ pid: 4242, folder: mine }, { pid: 5555, folder: reused }, { pid: 1, folder: mine }], kill)).toBe(1);
    expect(kill).toHaveBeenCalledWith(4242);
    expect(kill).toHaveBeenCalledTimes(1);
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("reads a shortened idle minute for tests, within bounds", () => {
  expect(minuteMs({})).toBe(60_000);
  expect(minuteMs({ EXP_CODE_DESKTOP_BROWSER_MINUTE_MS: "2000" })).toBe(2000);
  expect(minuteMs({ EXP_CODE_DESKTOP_BROWSER_MINUTE_MS: "5" })).toBe(60_000);
  expect(minuteMs({ EXP_CODE_DESKTOP_BROWSER_MINUTE_MS: "abc" })).toBe(60_000);
});
