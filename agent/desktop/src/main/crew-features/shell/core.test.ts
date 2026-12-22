import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import type { CrewBot, CrewChat, CrewQueueItem, CrewRoster, DesktopEvent } from "../../../shared.js";
import type { CrewFeatureContext, CrewRunPlan } from "../types.js";
import { CrewShell } from "./core.js";
import type { ShellPlatform } from "./platform.js";
import { unusedContext } from "../context.fixture.js";
import { testServices } from "../services.js";
import { botFields } from "../../../crew-bot.fixture.js";

const BOT = "11111111-1111-4111-8111-111111111111";
const CONVERSATION = "33333333-3333-4333-8333-333333333333";
let root = "";
afterEach(async () => { if (root) await rm(root, { recursive: true, force: true }); vi.useRealTimers(); });

async function setup(saved: Record<string, unknown> = {}, extensions: Record<string, unknown> = {}) {
  root = await mkdtemp(join(tmpdir(), "crew-shell-"));
  const bot: CrewBot = { id: BOT, name: "Ada", role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, conversationId: CONVERSATION, createdAt: 0, ...botFields(), extensions: structuredClone(extensions) };
  const roster: CrewRoster = { bots: [bot], channels: [] };
  const emitted: Array<{ name: string; payload: unknown }> = [];
  const sent: Array<{ chat: CrewChat; prompt: string; skill?: unknown }> = [];
  const banners: string[] = [];
  const working: string[] = [];
  const stopped: string[] = [];
  const store = new Map<string, unknown>(Object.entries(saved));
  // The run scheduler's queue and the roster's pause, as the app gives them (`ctx.app`).
  const queue: CrewQueueItem[] = [];
  const wakes: number[] = [];
  const ctx: CrewFeatureContext = {
    ...unusedContext(),
    id: "shell", dataDir: root,
    readJson: async (file, fallback) => (store.has(file) ? structuredClone(store.get(file)) : fallback) as never,
    writeJson: async (file, value) => { store.set(file, structuredClone(value)); },
    roster: () => structuredClone(roster), chatFor: (id) => id === CONVERSATION ? { kind: "bot", id: BOT } : null,
    setExtension: async (_chat, value) => { if (value === undefined) delete bot.extensions.shell; else bot.extensions.shell = structuredClone(value); },
    emit: (name, payload) => emitted.push({ name, payload }),
    send: async (chat, prompt, skill) => { sent.push({ chat, prompt, ...(skill ? { skill } : {}) }); return { id: CONVERSATION, title: "Ada", workspace: "", updatedAt: 0, runs: [] }; },
    app: testServices({
      queue: {
        list: () => structuredClone(queue),
        cancel: async (id) => { queue.splice(queue.findIndex((item) => item.id === id), 1); },
        adopt: async (items) => { queue.push(...structuredClone(items)); return items.length; },
        wake: () => { wakes.push(Date.now()); },
      },
      pause: {
        bot: async (id, paused) => { if (id === bot.id) bot.paused = paused; },
        all: async (paused) => { bot.paused = paused; },
      },
    }),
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
  return { shell, bot, emitted, sent, banners, working, stopped, plan, queue, wakes, store };
}

it("keeps a capped bot's messages waiting in the run scheduler's queue, and wakes it when the cap is raised", async () => {
  const { shell, banners, plan, queue, wakes } = await setup();
  await shell.setBotCap(BOT, { credits: 5, period: "day" });
  expect(shell.capped(plan("first"))).toBe(false);
  shell.runStarted({ kind: "bot", id: BOT }, CONVERSATION, "run-1");
  shell.observe({ type: "events", conversationId: CONVERSATION, runId: "run-1", index: 0, events: [{ seq: 1, ts: 0, type: "turn", model: "m", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd: 0.06, durationMs: 1, stopReason: "stop" }] });
  shell.runEnded({ kind: "bot", id: BOT }, CONVERSATION, "run-1", "complete");
  expect(banners).toContain("Ada reached its spend cap");
  expect(shell.status().bots[BOT]).toMatchObject({ hold: "cap", cap: { reached: true, spent: 6 } });
  expect(shell.capped(plan("second"))).toBe(true);
  // The scheduler keeps it with the reason "cap"; the shell shows it as a waiting message.
  queue.push({ id: "q1", chat: { kind: "bot", id: BOT }, conversationId: CONVERSATION, botId: BOT, prompt: "second", reason: "cap", since: 1 });
  expect(shell.status().held).toMatchObject([{ id: "q1", prompt: "second", reason: "cap" }]);
  // A second charge in the same window does not notify again.
  shell.runStarted({ kind: "bot", id: BOT }, CONVERSATION, "run-2");
  shell.observe({ type: "events", conversationId: CONVERSATION, runId: "run-2", index: 1, events: [{ seq: 1, ts: 0, type: "turn", model: "m", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd: 0.01, durationMs: 1, stopReason: "stop" }] });
  expect(banners.filter((title) => title.includes("spend cap"))).toHaveLength(1);
  const before = wakes.length;
  await shell.setBotCap(BOT, { credits: 50, period: "day" });
  expect(shell.capped(plan("second"))).toBe(false);
  expect(wakes.length).toBe(before + 1);
  await shell.discardHeld("q1");
  expect(queue).toEqual([]);
});

it("tells other features why a chat would hold a message, with the cap behind it", async () => {
  const { shell, plan } = await setup();
  const chat = { kind: "bot" as const, id: BOT };
  expect(shell.holdFor(chat)).toBeNull();
  await shell.setBotCap(BOT, { credits: 5, period: "day" });
  shell.runStarted(chat, CONVERSATION, "run-1");
  shell.observe({ type: "events", conversationId: CONVERSATION, runId: "run-1", index: 0, events: [{ seq: 1, ts: 0, type: "turn", model: "m", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd: 0.06, durationMs: 1, stopReason: "stop" }] });
  shell.runEnded(chat, CONVERSATION, "run-1", "complete");
  const hold = shell.holdFor(chat);
  expect(hold).toMatchObject({ reason: "cap", cap: { credits: 5, period: "day" } });
  expect(hold?.cap?.resetsAt).toBeGreaterThan(Date.now());
  // The same decision the scheduler asks for a message.
  expect(shell.capped(plan("x"))).toBe(true);
  // "Unattended only": the person's message goes; a routine (a feature's run) still waits and its hold still reads.
  await shell.changeSettings({ capStops: "unattended" });
  expect(shell.capped({ ...plan("mine"), origin: "person" })).toBe(false);
  expect(shell.capped({ ...plan("routine"), origin: "feature" })).toBe(true);
  expect(shell.holdFor(chat)).toMatchObject({ reason: "cap" });
  await shell.changeSettings({ capStops: "everything" });
  await shell.setPaused(BOT, true);
  expect(shell.holdFor(chat)).toEqual({ reason: "paused" });
  expect(shell.holdFor({ kind: "bot", id: "missing" })).toBeNull();
});

it("pauses through the roster's one pause state: stops the bot's run, and Pause every bot shows as every bot paused", async () => {
  const { shell, bot, working, stopped, plan } = await setup();
  working.push(CONVERSATION);
  expect(await shell.setPaused(BOT, true)).toBe(1);
  expect(stopped).toEqual([CONVERSATION]);
  expect(bot.paused).toBe(true);
  expect(shell.status().bots[BOT]).toMatchObject({ paused: true });
  // Pausing is not a cap: the scheduler holds the message as paused itself.
  expect(shell.capped(plan("later"))).toBe(false);
  await shell.setPaused(BOT, false);
  expect(bot.paused).toBe(false);
  await shell.setPausedAll(true);
  // With a single bot, every bot paused reads as that bot paused.
  expect(shell.status().bots[BOT]?.hold).toBe("paused");
  expect(shell.status().settings.pausedAll).toBe(true);
  await shell.changeSettings({ pausedAll: false });
  expect(bot.paused).toBe(false);
});

it("moves an older version's pause and held messages into the roster and the scheduler's queue once", async () => {
  const held = [{ id: "h1", chat: { kind: "bot", id: BOT }, botId: BOT, prompt: "kept", at: 5, reason: "cap", skill: { scope: "app", name: "report" } }];
  const { bot, queue, store, shell } = await setup({ "held.json": held, "settings.json": { pausedAll: true } }, { shell: { paused: true, notify: "off" } });
  expect(bot.paused).toBe(true);
  expect(bot.extensions.shell).toEqual({ notify: "off" });
  expect(shell.settings.pausedAll).toBe(false);
  expect(queue).toMatchObject([{ id: "h1", chat: { kind: "bot", id: BOT }, conversationId: CONVERSATION, botId: BOT, prompt: "kept", reason: "cap", since: 5, skill: { scope: "app", name: "report" } }]);
  expect(store.get("held.json")).toBeNull();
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

it("charges a teammate's delegated work to the teammate, caps a channel, and keeps a held message's skill", async () => {
  const { shell, bot, banners } = await setup();
  const roster = shell.ctx.roster();
  const orin = { ...bot, id: "55555555-5555-4555-8555-555555555555", name: "Orin", conversationId: "66666666-6666-4666-8666-666666666666", extensions: {} as Record<string, unknown> };
  const channel = { id: "77777777-7777-4777-8777-777777777777", name: "Team", leadId: BOT, memberIds: [orin.id], instructions: "", folder: { kind: "private" as const }, responder: "lead" as const, pinned: false, unread: false, conversationId: "88888888-8888-4888-8888-888888888888", createdAt: 0, ...botFields(), extensions: {} as Record<string, unknown> };
  // The fake roster is read through ctx.roster(); give it the teammate and the channel.
  (shell.ctx as { roster: () => typeof roster }).roster = () => ({ bots: [bot, orin], channels: [channel] });
  (shell.ctx as { setExtension: (chat: CrewChat, value: unknown) => Promise<void> }).setExtension = async (chat, value) => {
    const record = chat.kind === "bot" ? (chat.id === BOT ? bot : orin) : channel;
    if (value === undefined) delete record.extensions.shell; else record.extensions.shell = structuredClone(value);
  };
  const chat = { kind: "channel" as const, id: channel.id };
  shell.runStarted(chat, channel.conversationId, "c1");
  shell.observe({ type: "events", conversationId: channel.conversationId, runId: "c1", index: 0, events: [
    { seq: 1, ts: 0, type: "turn", model: "m", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd: 0.01, durationMs: 1, stopReason: "stop" },
    { seq: 2, ts: 0, type: "tool_end", id: "t", name: "subagent", isError: false, output: "", durationMs: 1, spend: [{ agent: "orin", model: "small", costUsd: 0.04 }] },
  ] });
  expect(shell.status().bots[BOT]?.spend.today).toBe(1);
  expect(shell.status().bots[orin.id]?.spend.today).toBe(4);
  await shell.setChannelCap(channel.id, { credits: 5, period: "month" });
  expect(shell.status().channels[channel.id]).toMatchObject({ hold: "channel-cap", cap: { spent: 5, reached: true } });
  shell.runEnded(chat, channel.conversationId, "c1", "complete");
  const plan: CrewRunPlan = { chat, conversationId: channel.conversationId, prompt: "run the report", speaker: bot, channel, teammates: [orin], skill: { scope: "app", name: "report" } };
  expect(shell.capped(plan)).toBe(true);
  await shell.setChannelCap(channel.id, null);
  expect(shell.capped(plan)).toBe(false);
  // Orin is paused: the lead is told not to hand it work.
  orin.paused = true;
  expect(shell.teammateNotes(plan)).toContain("orin (paused)");
  expect(banners.some((title) => title.includes("Team"))).toBe(true);
});


it("tells the person about a waiting card, says a reply's first paragraph, and lets a bot mark only news as read (GP-06)", async () => {
  const { shell, banners } = await setup();
  const chat = { kind: "bot" as const, id: BOT };
  shell.runStarted(chat, CONVERSATION, "run-1");
  shell.observe({ type: "events", conversationId: CONVERSATION, runId: "run-1", index: 0, events: [{ seq: 1, ts: 0, type: "tool_start", id: "t1", name: "request_login", args: { site: "https://a.com", why: "To read the invoices." } }] });
  shell.runEnded(chat, CONVERSATION, "run-1", "complete");
  expect(banners).toEqual(["Ada needs you"]);
  shell.runStarted(chat, CONVERSATION, "run-2");
  shell.observe({ type: "events", conversationId: CONVERSATION, runId: "run-2", index: 1, events: [{ seq: 1, ts: 0, type: "text", delta: "**Done.** Here:\n```js\nx()\n```" }] });
  shell.runEnded(chat, CONVERSATION, "run-2", "complete");
  const feed = shell.notifier.feed();
  expect(feed.map((entry) => [entry.kind, entry.body])).toEqual([["done", "Done. Here:"], ["needs-you", "To read the invoices."]]);
  expect(shell.notifier.markReadBy(feed.map((entry) => entry.id))).toBe(1);
  expect(shell.notifier.feed().map((entry) => entry.read)).toEqual([true, false]);
  // With the feed off, banners still show and nothing is kept.
  await shell.changeSettings({ notifications: { ...shell.settings.notifications, feed: false } });
  shell.notifier.notify({ kind: "info", title: "Note", body: "x" });
  expect(banners.at(-1)).toBe("Note");
  expect(shell.notifier.feed()).toHaveLength(2);
});
