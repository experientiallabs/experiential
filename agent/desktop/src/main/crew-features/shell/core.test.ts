import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import type { CrewBot, CrewChat, CrewRoster, DesktopEvent } from "../../../shared.js";
import type { CrewFeatureContext, CrewRunPlan } from "../types.js";
import { CrewShell } from "./core.js";
import type { ShellPlatform } from "./platform.js";

const BOT = "11111111-1111-4111-8111-111111111111";
const CONVERSATION = "33333333-3333-4333-8333-333333333333";
let root = "";
afterEach(async () => { if (root) await rm(root, { recursive: true, force: true }); vi.useRealTimers(); });

async function setup() {
  root = await mkdtemp(join(tmpdir(), "crew-shell-"));
  const bot: CrewBot = { id: BOT, name: "Ada", role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, conversationId: CONVERSATION, createdAt: 0, extensions: {} };
  const roster: CrewRoster = { bots: [bot], channels: [] };
  const emitted: Array<{ name: string; payload: unknown }> = [];
  const sent: Array<{ chat: CrewChat; prompt: string }> = [];
  const banners: string[] = [];
  const working: string[] = [];
  const stopped: string[] = [];
  const store = new Map<string, unknown>();
  const ctx: CrewFeatureContext = {
    id: "shell", dataDir: root,
    readJson: async (file, fallback) => (store.has(file) ? structuredClone(store.get(file)) : fallback) as never,
    writeJson: async (file, value) => { store.set(file, structuredClone(value)); },
    roster: () => structuredClone(roster), chatFor: (id) => id === CONVERSATION ? { kind: "bot", id: BOT } : null,
    setExtension: async (_chat, value) => { if (value === undefined) delete bot.extensions.shell; else bot.extensions.shell = structuredClone(value); },
    emit: (name, payload) => emitted.push({ name, payload }),
    send: async (chat, prompt) => { sent.push({ chat, prompt }); return { id: CONVERSATION, title: "Ada", workspace: "", updatedAt: 0, runs: [] }; },
  };
  const platform: ShellPlatform = {
    showNotification: (banner) => { banners.push(banner.title); return { close: () => {} }; },
    setBadge: () => {}, setTray: () => {}, loginSupported: () => false, setOpenAtLogin: () => {}, keepAwake: () => {}, onBattery: () => false, onPowerChange: () => {},
    showWindow: () => {}, windowFocused: () => false, onWindowFocus: () => {}, stop: async (id) => { stopped.push(id); }, working: () => working,
    slots: () => ({ active: working.length, queued: 0, limit: 6 }), workingDirectory: async () => root, approvals: () => [],
    encryption: { available: async () => true, encrypt: async (value) => Buffer.from(value), decrypt: async (value) => value.toString() },
    chooseSavePath: async () => null, chooseOpenPath: async () => null, openPath: async () => {}, openSystemNotificationSettings: async () => {}, copy: () => {},
    about: () => ({ version: "1", electron: "1", chrome: "1", node: "1", platform: "test" }), systemLocale: () => "en-US", systemUserName: () => "Sam",
    emit: (_event: DesktopEvent) => {}, quit: () => {}, onboardingOff: false,
  };
  const shell = new CrewShell(ctx, platform);
  await shell.start();
  const plan = (prompt: string): CrewRunPlan => ({ chat: { kind: "bot", id: BOT }, conversationId: CONVERSATION, prompt, speaker: structuredClone(bot), teammates: [] });
  return { shell, bot, emitted, sent, banners, working, stopped, plan };
}

it("pauses a bot at its cap, keeps its messages and sends them when the cap is raised", async () => {
  const { shell, sent, banners, plan } = await setup();
  await shell.setBotCap(BOT, { credits: 5, period: "day" });
  expect(await shell.hold(plan("first"))).toBe(false);
  shell.runStarted({ kind: "bot", id: BOT }, CONVERSATION, "run-1");
  shell.observe({ type: "events", conversationId: CONVERSATION, runId: "run-1", index: 0, events: [{ seq: 1, ts: 0, type: "turn", model: "m", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd: 0.06, durationMs: 1, stopReason: "stop" }] });
  shell.runEnded({ kind: "bot", id: BOT }, CONVERSATION, "run-1", "complete");
  expect(banners).toContain("Ada reached its spend cap");
  expect(shell.status().bots[BOT]).toMatchObject({ hold: "cap", cap: { reached: true, spent: 6 } });
  expect(await shell.hold(plan("second"))).toBe(true);
  expect(await shell.hold(plan("third"))).toBe(true);
  expect(shell.status().held.map((entry) => entry.prompt)).toEqual(["second", "third"]);
  // A second charge in the same window does not notify again.
  shell.runStarted({ kind: "bot", id: BOT }, CONVERSATION, "run-2");
  shell.observe({ type: "events", conversationId: CONVERSATION, runId: "run-2", index: 1, events: [{ seq: 1, ts: 0, type: "turn", model: "m", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd: 0.01, durationMs: 1, stopReason: "stop" }] });
  expect(banners.filter((title) => title.includes("spend cap"))).toHaveLength(1);
  await shell.setBotCap(BOT, { credits: 50, period: "day" });
  // One message per chat at a time: the next goes when this run ends.
  expect(sent.map((entry) => entry.prompt)).toEqual(["second"]);
  expect(shell.status().held.map((entry) => entry.prompt)).toEqual(["third"]);
});

it("pausing stops the bot's run, keeps new messages and resuming sends them", async () => {
  const { shell, working, stopped, sent, plan } = await setup();
  working.push(CONVERSATION);
  expect(await shell.setPaused(BOT, true)).toBe(1);
  expect(stopped).toEqual([CONVERSATION]);
  working.length = 0;
  expect(await shell.hold(plan("later"))).toBe(true);
  expect(shell.status().bots[BOT]?.hold).toBe("paused");
  await shell.setPaused(BOT, false);
  expect(sent.map((entry) => entry.prompt)).toEqual(["later"]);
  await shell.setPausedAll(true);
  expect(await shell.hold(plan("all"))).toBe(true);
  expect(shell.status().bots[BOT]?.hold).toBe("all-paused");
});

it("notifies a finished run with its last reply, a question once, and nothing after a stop", async () => {
  const { shell, banners } = await setup();
  const chat = { kind: "bot" as const, id: BOT };
  shell.runStarted(chat, CONVERSATION, "r1");
  shell.observe({ type: "events", conversationId: CONVERSATION, runId: "r1", index: 0, events: [{ seq: 1, ts: 0, type: "text", delta: "Done: the report is ready." }] });
  shell.runEnded(chat, CONVERSATION, "r1", "complete");
  shell.runStarted(chat, CONVERSATION, "r2");
  shell.observe({ type: "events", conversationId: CONVERSATION, runId: "r2", index: 1, events: [{ seq: 1, ts: 0, type: "question", id: "q", question: "Which one?", options: [] }] });
  shell.runEnded(chat, CONVERSATION, "r2", "complete");
  shell.runStarted(chat, CONVERSATION, "r3");
  shell.runEnded(chat, CONVERSATION, "r3", "aborted");
  expect(banners).toEqual(["Ada", "Ada asked you"]);
  expect(shell.feed()[1]).toMatchObject({ body: "Done: the report is ready.", kind: "done" });
});

it("holds a link until the window is ready and opens only existing chats", async () => {
  const { shell, emitted } = await setup();
  shell.openLink(`exp-crew://bot/${BOT}`);
  expect(emitted.filter((event) => event.name === "open")).toHaveLength(0);
  shell.ready();
  expect(emitted.filter((event) => event.name === "open")).toEqual([{ name: "open", payload: { kind: "bot", id: BOT } }]);
  shell.openLink("exp-crew://bot/99999999-9999-4999-8999-999999999999");
  expect(emitted.at(-1)).toEqual({ name: "notice", payload: "That bot is no longer here." });
});

it("asks for first-run setup on an empty profile only, and speaks the chosen language", async () => {
  const { shell } = await setup();
  // The test roster has a bot, so an existing crew is marked as set up.
  expect(shell.status().onboarding.needed).toBe(false);
  await shell.changeSettings({ language: "de" });
  expect(shell.status().locale).toBe("de");
});
