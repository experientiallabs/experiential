import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Conversation, CrewBot } from "../../shared.js";
import type { ComputerOverview } from "../crew/computer/api.js";
import { memoryPlatform } from "../crew/computer/platform.js";
import type { LocalSandboxes } from "../crew/computer/sandbox.js";
import { StubComputerDriver } from "../crew/computer/stub-driver.js";
import { CrewRosterStore, type CrewHost, type CrewRunPlan } from "../crew.js";
import { createComputerFeature, placeOf, STOP_SHORTCUT } from "./computer.js";
import { CrewFeatureHost } from "./host.js";
import type { RunListener } from "../service.js";
import type { Modifier, NativeHelper } from "../crew/native/helper.js";

let root: string;
let roster: CrewRosterStore;
let handlers: Map<string, (...args: unknown[]) => unknown>;
const conversations = new Map<string, Conversation>();
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "crew-computer-"));
  handlers = new Map();
  const host: CrewHost = {
    store: {
      newConversation: async () => {
        const conversation: Conversation = { id: randomUUID(), title: "New conversation", workspace: root, updatedAt: 0, runs: [], connectors: [] };
        conversations.set(conversation.id, conversation);
        return conversation;
      },
      get: (id) => conversations.get(id)!, save: async () => {}, setConnectors: async (id) => conversations.get(id)!,
    },
    send: async (id) => conversations.get(id)!, deleteConversation: async (id) => { conversations.delete(id); },
    connectedAccounts: async () => [], confirm: async () => true,
  };
  roster = new CrewRosterStore(join(root, "crew"), host);
  await roster.load();
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

let models: { id: string; vision?: boolean }[] = [];
let runListeners: RunListener[] = [];
async function start(granted = true, helper: NativeHelper | null = null) {
  const platform = memoryPlatform(new StubComputerDriver(granted), helper);
  runListeners = [];
  const sandboxes = { status: vi.fn(async () => ({ state: "missing" })), remove: vi.fn() } as unknown as LocalSandboxes;
  const feature = createComputerFeature({ platform: async () => platform, sandboxes, settleMs: 0 });
  const send = vi.fn(async () => conversations.values().next().value!);
  const stop = vi.fn(async () => {});
  const app = new CrewFeatureHost([feature], {
    root: join(root, "crew"), roster, emit: () => {}, listen: (listener) => { runListeners.push(listener); }, handle: (channel, action) => { handlers.set(channel, action); }, send, stop, models: () => models,
  });
  await app.start();
  const call = (name: string, ...args: unknown[]) => handlers.get(`desktop:crew-computer:${name}`)!(...args);
  const bot = await roster.saveBot(null, { name: "Nova", role: "Engineer", personality: "", model: "m", color: "green" });
  const plan = (speaker: CrewBot): CrewRunPlan => ({ chat: { kind: "bot", id: speaker.id }, conversationId: speaker.conversationId, prompt: "", speaker, teammates: [] });
  const names = async () => ((await app.extend(plan(roster.roster().bots.find((entry) => entry.id === bot.id)!))).tools ?? []).flatMap((session) => session.tools.map((tool) => tool.name));
  return { app, platform, call, bot, names, send, stop, plan };
}

it("offers nothing until the user lets a bot use the Mac and turns computer use on", async () => {
  const { call, bot, names, platform } = await start();
  // A bot without a computer can only ask for one.
  expect(await names()).toEqual(["request_computer"]);
  await call("setPlace", bot.id, "mac");
  expect(placeOf(roster.roster().bots[0])).toBe("mac");
  expect(await names()).toEqual([]);
  expect(platform.shortcuts.has(STOP_SHORTCUT)).toBe(false);
  const overview = await call("setSettings", { enabled: true }) as ComputerOverview;
  expect(overview).toMatchObject({ settings: { enabled: true }, shortcut: { accelerator: STOP_SHORTCUT, registered: true }, driver: "stub", permissions: { screen: "granted", accessibility: true } });
  expect(platform.shortcuts.has(STOP_SHORTCUT)).toBe(true);
  expect(await names()).toContain("computer_click");
  expect(await names()).toContain("computer_view_frame");
  await call("setPlace", bot.id, "sandbox");
  const sandboxTools = await names();
  expect(sandboxTools).toContain("sandbox_exec");
  expect(sandboxTools).toContain("computer_click");
  expect(sandboxTools).toContain("computer_view_frame");
  await call("setPlace", bot.id, "off");
  expect(roster.roster().bots[0]!.extensions.computer).toBeUndefined();
  await expect(call("setPlace", bot.id, "cloud")).rejects.toThrow(/Choose where/);
  await expect(call("setSettings", { enabled: "yes" })).rejects.toThrow(/Invalid settings/);
  await call("setSettings", { enabled: false });
  expect(platform.shortcuts.has(STOP_SHORTCUT)).toBe(false);
});

it("the stop shortcut stops the runs that use the screen", async () => {
  const { call, bot, platform, stop, app, plan } = await start();
  await call("setSettings", { enabled: true });
  await call("setPlace", bot.id, "mac");
  const tools = (await app.extend(plan(roster.roster().bots[0]!))).tools!;
  const waiting = tools[0]!.call("computer_wait", { seconds: 20 }, new AbortController().signal, async () => true);
  await new Promise((resolve) => setTimeout(resolve, 20));
  platform.shortcuts.get(STOP_SHORTCUT)!();
  await expect(waiting).rejects.toThrow(/Computer use stopped/);
  expect(stop).toHaveBeenCalledWith(bot.conversationId);
});

it("point and ask sends the question with the captured picture's id; previews skip unchanged pictures", async () => {
  const { call, bot, send } = await start();
  const capture = await call("pointCapture", bot.conversationId) as { id: string; dataUrl: string };
  expect(capture.dataUrl).toMatch(/^data:image\/png;base64,/);
  await call("ask", { kind: "bot", id: bot.id }, capture.id, { x: 10, y: 20, width: 100, height: 50 }, "What is this button?");
  expect(send).toHaveBeenCalledWith({ kind: "bot", id: bot.id }, expect.stringContaining(`What is this button?\n\n(I pointed at the area from 10,20 to 110,70 of picture ${capture.id}`));
  await expect(call("ask", { kind: "bot", id: bot.id }, "f-nope", null, "?")).rejects.toThrow(/Capture the screen again/);
  const first = await call("preview", null) as { hash: string };
  expect(await call("preview", first.hash)).toBeNull();
  // The area went along as its own, cropped picture.
  const frames = await call("frames", bot.conversationId) as { id: string; caption: string; width: number; height: number }[];
  expect(frames.map((frame) => [frame.caption, frame.width, frame.height])).toEqual([["The part of the screen you pointed at", 480, 300], ["The area you pointed at", 100, 50]]);
  expect(send).toHaveBeenCalledWith(expect.anything(), expect.stringContaining(`Picture ${frames[1]!.id} is that area alone.`));
  await expect(call("frames", "not-a-chat")).rejects.toThrow(/no longer exists/);
});

it("fails closed without Screen Recording", async () => {
  const { call, bot } = await start(false);
  await expect(call("preview", null)).rejects.toThrow(/Allow Screen Recording/);
  await expect(call("pointCapture", bot.conversationId)).rejects.toThrow(/Allow Screen Recording/);
});

it("Take control holds every tool of a bot that may use the Mac, but not its computer tools", async () => {
  const { call, bot, app, plan } = await start();
  await call("setPlace", bot.id, "mac");
  const gate = (await app.extend(plan(roster.roster().bots[0]!))).gate!;
  await gate("bash", new AbortController().signal);
  await call("take");
  let passed = false;
  const held = gate("write", new AbortController().signal).then(() => { passed = true; });
  await gate("computer_screenshot", new AbortController().signal);
  await new Promise((resolve) => setTimeout(resolve, 10));
  expect(passed).toBe(false);
  await call("handBack");
  await held;
  expect(passed).toBe(true);
  await call("setPlace", bot.id, "off");
  expect((await app.extend(plan(roster.roster().bots[0]!))).gate).toBeUndefined();
});

it("shows a menu-bar item while a bot uses the screen, and marks where it clicks", async () => {
  const { call, bot, platform, app, plan } = await start();
  await call("setSettings", { enabled: true });
  await call("setPlace", bot.id, "mac");
  const tools = (await app.extend(plan(roster.roster().bots[0]!))).tools!;
  const allow = async () => true;
  await tools[0]!.call("computer_screenshot", {}, new AbortController().signal, allow);
  await tools[0]!.call("computer_click", { x: 10, y: 10, target: "Send" }, new AbortController().signal, allow);
  const titles = platform.menus.map((menu) => menu?.title ?? null);
  expect(titles).toContain("Nova is using this Mac");
  expect(titles.at(-1)).toBeNull();
  expect(platform.pointers).toEqual([{ at: { x: 30, y: 30 }, label: "Nova" }]);
  await call("take");
  expect(platform.menus.at(-1)?.items.map((item) => item.label)).toContain("Hand back");
  await call("handBack");
});

it("saves a turn's computer steps and replays them without the model, also as a bot tool", async () => {
  const { call, bot, app, plan, platform } = await start();
  await call("setSettings", { enabled: true });
  await call("setPlace", bot.id, "mac");
  const routine = await call("saveSteps", bot.id, "Send the draft", [
    { tool: "computer_screenshot", args: {} },
    { tool: "computer_click", args: { x: 100, y: 50, target: "Send" } },
    { tool: "computer_key", args: { keys: "return" } },
  ], "Send the draft to Lin.") as { id: string; steps: unknown[] };
  expect(routine.steps).toHaveLength(2);
  // The same request later points the bot at its saved steps; another request does not.
  const asked = (prompt: string) => app.extend({ ...plan(roster.roster().bots[0]!), prompt });
  expect((await asked("send the draft to lin")).context).toMatch(/computer_run_steps.*"Send the draft"|"Send the draft".*computer_run_steps/s);
  expect((await asked("send something else")).context ?? "").not.toMatch(/computer_run_steps/);
  const driver = platform.driver as StubComputerDriver;
  expect(await call("replaySteps", bot.id, routine.id)).toMatch(/^Ran "Send the draft": 2 steps\./);
  expect(driver.actions.map((action) => action.kind)).toEqual(["click", "key"]);
  const tools = (await app.extend(plan(roster.roster().bots[0]!))).tools!;
  expect(tools[0]!.tools.map((tool) => tool.name)).toContain("computer_run_steps");
  expect(await tools[0]!.call("computer_run_steps", { name: "send the draft" }, new AbortController().signal, async () => true)).toMatch(/Ran/);
  expect((await call("steps", bot.id) as { runs: number }[])[0]!.runs).toBe(2);
  await call("setPlace", bot.id, "off");
  await expect(call("replaySteps", bot.id, routine.id)).rejects.toThrow(/may not use this Mac/);
});

it("under Auto a bot picks a computer per conversation; the user's pin overrides the bot's setting", async () => {
  const { call, bot, app, plan } = await start();
  await call("setSettings", { enabled: true });
  await call("setPlace", bot.id, "auto");
  const session = (await app.extend(plan(roster.roster().bots[0]!))).tools![0]!;
  const names = session.tools.map((tool) => tool.name);
  expect(names).toEqual(expect.arrayContaining(["computer_select", "computer_click", "sandbox_exec"]));
  const allow = async () => true;
  const signal = new AbortController().signal;
  await expect(session.call("computer_screenshot", {}, signal, allow)).rejects.toThrow(/Pick a computer first/);
  expect(await session.call("computer_select", {}, signal, allow)).toMatch(/mac \(ready\)/);
  expect(await session.call("computer_select", { place: "mac" }, signal, allow)).toMatch(/now works on this Mac/);
  expect(await session.call("computer_screenshot", {}, signal, allow)).toMatchObject({ text: expect.stringMatching(/^Screenshot/) });
  expect(await call("pin", bot.conversationId)).toEqual({ place: "mac", by: "bot" });
  // The user's pin wins: "off" for this chat removes the computer.
  await call("setPin", bot.conversationId, "off");
  expect((await app.extend(plan(roster.roster().bots[0]!))).tools?.[0]?.tools.map((tool) => tool.name) ?? []).not.toContain("computer_click");
  await call("setPin", bot.conversationId, null);
  await expect(call("setPin", bot.conversationId, "cloud")).rejects.toThrow(/Choose where/);
});

it("a bot may ask for a computer, the user may turn its shell off, and Settings lists who works where", async () => {
  const { call, bot, app, plan } = await start();
  const session = (await app.extend(plan(roster.roster().bots[0]!))).tools![0]!;
  expect(await session.call("request_computer", { place: "sandbox", reason: "To build the project" }, new AbortController().signal, async () => true)).toMatch(/allowed your private sandbox/);
  expect(placeOf(roster.roster().bots[0])).toBe("sandbox");
  await call("setShell", bot.id, false);
  const gate = (await app.extend(plan(roster.roster().bots[0]!))).gate!;
  await expect(gate("bash", new AbortController().signal)).rejects.toThrow(/turned off shell commands/);
  await gate("read", new AbortController().signal);
  await call("setPlace", bot.id, "mac");
  expect(roster.roster().bots[0]!.extensions.computer).toMatchObject({ place: "mac", shell: false });
  expect(await call("computers")).toEqual([{ botId: bot.id, name: "Nova", place: "mac", working: false, frame: null }]);
  await call("setSettings", { savedSteps: false });
  await expect(call("saveSteps", bot.id, "x", [])).rejects.toThrow(/off in Settings/);
});

it("withholds the screen tools from a model that takes no pictures, unless the chat allows it", async () => {
  const { call, bot, names } = await start();
  await call("setSettings", { enabled: true });
  await call("setPlace", bot.id, "mac");
  models = [{ id: "m", vision: false }];
  try {
    expect(await names()).not.toContain("computer_click");
    await call("setVisionOverride", bot.conversationId, true);
    expect(await call("visionOverride", bot.conversationId)).toBe(true);
    expect(await names()).toContain("computer_click");
  } finally { models = []; }
});

it("a question from beside the pointer shows the bot's reply in the same box as it streams", async () => {
  const flags = new Set<(held: Modifier[]) => void>();
  const helper = {
    status: { status: "running", restarts: 0, problem: null },
    onFlags: (listener: (held: Modifier[]) => void) => { flags.add(listener); return () => flags.delete(listener); },
    start: async () => {}, stop: () => {}, pointer: async () => ({ x: 20, y: 20 }), element: async () => ({}), permissions: async () => ({ accessibility: true, screen: true }),
  } as unknown as NativeHelper;
  const { call, bot, platform, send } = await start(true, helper);
  await call("setSettings", { enabled: true, pointAnywhere: true });
  await call("focus", { kind: "bot", id: bot.id });
  platform.answers.push("What is this?");
  for (const listener of flags) listener(["control", "option"]);
  await new Promise((resolve) => setTimeout(resolve, 320));
  for (const listener of flags) listener([]);
  await vi.waitFor(() => expect(send).toHaveBeenCalled());
  await vi.waitFor(() => expect(platform.boxes[0]!.updates.at(-1)?.status).toBe("Nova is working"));
  const run = { conversationId: bot.conversationId, runId: "r1" };
  for (const listener of runListeners) listener.events?.(run, [{ seq: 1, ts: 0, type: "text", delta: "It is the Send " }, { seq: 2, ts: 0, type: "text", delta: "button." }] as never);
  expect(platform.boxes[0]!.updates.at(-1)).toMatchObject({ status: "Answering", text: "It is the Send button." });
  for (const listener of runListeners) listener.ended?.({ ...run, status: "complete" });
  await vi.waitFor(() => expect(platform.boxes[0]!.updates.at(-1)).toMatchObject({ status: "Done", done: true }));
  await call("setSettings", { pointAnywhere: false, enabled: false });
});

it("says in the menu bar why a bot could not use this Mac, with the fix, until access is granted", async () => {
  const { call, bot, platform, app, plan } = await start(false);
  await call("setSettings", { enabled: true });
  await call("setPlace", bot.id, "mac");
  const tools = (await app.extend(plan(roster.roster().bots[0]!))).tools!;
  await expect(tools[0]!.call("computer_screenshot", {}, new AbortController().signal, async () => true)).rejects.toThrow(/needs Screen Recording/);
  const menu = platform.menus.at(-1)!;
  expect(menu.title).toBe("Nova can't use this Mac");
  expect(menu.items.map((item) => item.label)).toEqual(["Nova can't use this Mac", "Screen Recording isn't allowed for this app.", "Open its Screen tab to allow it", "Dismiss"]);
  menu.items.find((item) => item.label === "Dismiss")!.action!();
  expect(platform.menus.at(-1)).toBeNull();
});
