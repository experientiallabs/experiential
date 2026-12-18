import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CrewBot, DesktopState } from "../../../shared.js";
import { registerHello } from "../features/hello.fixture.js";
import { CrewViewContext, crewFeature } from "../view.js";
import { chatMenuItems } from "./chat-menu.js";
import { composerAccessories } from "./composer.js";
import { messageRenderers } from "./messages.js";
import { profileTabs } from "./profile-tabs.js";
import { defineSlot } from "./registry.js";
import { sidebarSections } from "./sidebar.js";
import type { CrewView } from "./types.js";

const invoke = vi.fn(async (..._args: unknown[]) => 3 as unknown);
const bot: CrewBot = { id: "b", name: "Nova", role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false,
  unread: false, paused: false, archivedAt: null, conversationId: "c", threads: [], folders: [], threadMeta: {}, createdAt: 0, extensions: { hello: { waves: 2 } },
  settings: { reasoningEffort: null, fallbackModels: [], threadLimit: null, replyStyle: "default", approval: { level: "ask", allowlist: [] }, folder: { kind: "private" }, checkWork: { enabled: false, checker: "model", model: null }, keepWarm: "default" } };
const view = { roster: { bots: [bot], channels: [] }, state: {} as DesktopState, selected: { kind: "bot", id: "b" }, bot, conversationId: "c", turns: [], reviews: [],
  activity: () => ({ working: false, queued: false, awaitingApproval: false, unread: false }), select: vi.fn(), refresh: vi.fn(), report: vi.fn(), insert: vi.fn(), openSettings: vi.fn(), confirm: vi.fn(async () => true) } satisfies CrewView;
let unregister: () => void;
beforeEach(() => {
  vi.stubGlobal("window", { desktop: { crew: { invoke }, onEvent: () => () => {} } });
  unregister = registerHello();
});
afterEach(() => { unregister(); vi.unstubAllGlobals(); });

it("orders entries, refuses duplicate and malformed ids, and forgets an unregistered entry", () => {
  const slot = defineSlot<{ id: string; order?: number }>("test");
  slot.register({ id: "late", order: 200 });
  slot.register({ id: "first" });
  slot.register({ id: "early", order: 10 });
  expect(slot.entries().map((entry) => entry.id)).toEqual(["early", "first", "late"]);
  expect(() => slot.register({ id: "first" })).toThrow(/Two entries of the test slot/);
  expect(() => slot.register({ id: "Bad id" })).toThrow(/lowercase/);
  slot.unregister("first");
  expect(slot.entries().map((entry) => entry.id)).toEqual(["early", "late"]);
});

it("lets a feature fill every slot it registers from its own file", async () => {
  expect(sidebarSections.entries().map((entry) => entry.id)).toEqual(["hello"]);
  const html = (node: React.ReactNode) => renderToStaticMarkup(<CrewViewContext.Provider value={view}>{node}</CrewViewContext.Provider>);
  expect(html(sidebarSections.entries()[0]!.render(view))).toContain("No greetings yet.");
  const tab = profileTabs.entries()[0]!;
  expect(tab.appliesTo).toEqual(["bot"]);
  expect(html(tab.render({ chat: { kind: "bot", id: "b" }, bot, view }))).toContain("Nova waved 2 times.");
  const card = messageRenderers.entries()[0]!;
  expect("tool" in card && card.tool).toBe("hello_wave");
  if ("tool" in card) expect(html(card.render({ tool: { name: "hello_wave", args: {}, output: "Nova waved (1 so far).", done: true, error: false }, toolId: "t", turn: { id: "r", index: 0, events: [] }, running: false, view }))).toContain("Nova waved (1 so far).");
  expect(html(composerAccessories.entries()[0]!.render({ chat: { kind: "bot", id: "b" }, view }))).toContain("Insert a greeting");
  invoke.mockResolvedValueOnce("Hello, Nova!");
  await chatMenuItems.entries()[0]!.run(bot, view);
  expect(invoke).toHaveBeenCalledWith("hello", "greet", "Nova");
  expect(view.report).toHaveBeenCalledWith("Hello, Nova!");
});

it("calls a feature's host handlers through the one generic invoke", async () => {
  expect(await crewFeature<{ count(): Promise<number> }>("hello").count()).toBe(3);
  expect(invoke).toHaveBeenLastCalledWith("hello", "count");
});
