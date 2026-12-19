import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CrewBot, DesktopState, Turn } from "../../../shared.js";
import type { CrewView } from "../slots/types.js";
import { botFields } from "../../../crew-bot.fixture.js";

const bot: CrewBot = { id: "b", name: "Scout", role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false,
  unread: false, conversationId: "c", createdAt: 0, ...botFields(), extensions: {} };
const view = { roster: { bots: [bot], channels: [] }, state: {} as DesktopState, selected: { kind: "bot", id: "b" }, bot, conversationId: "c", turns: [], reviews: [],
  activity: () => ({ working: false, queued: false, awaitingApproval: false, unread: false }), select: vi.fn(), refresh: vi.fn(), report: vi.fn(), insert: vi.fn(), openSettings: vi.fn(), confirm: vi.fn(async () => true) } satisfies CrewView;

beforeEach(() => { vi.stubGlobal("window", { desktop: { crew: { invoke: vi.fn(async () => new Promise(() => {})) }, onEvent: () => () => {} } }); });
afterEach(() => { vi.unstubAllGlobals(); });

it("registers every entry point once and draws the cards it owns", async () => {
  await import("../features/automations.js");
  const { newItems, workspaceEntries } = await import("../slots/workspace.js");
  const { overlays } = await import("../slots/overlays.js");
  const { chatMenuItems } = await import("../slots/chat-menu.js");
  const { profileTabs } = await import("../slots/profile-tabs.js");
  const { messageRenderers } = await import("../slots/messages.js");
  const { headerActions } = await import("../slots/header.js");
  for (const slot of [workspaceEntries, overlays, profileTabs]) expect(slot.entries().some((entry) => entry.id === "automations")).toBe(true);
  // Round 5 M9: a bot's row menu does not repeat the Automations tab.
  expect(chatMenuItems.entries().some((entry) => entry.id === "automations")).toBe(false);
  // M16: no automation count in the window header; only the goal item and the Goals button live there.
  expect(headerActions.entries().map((entry) => entry.id).filter((id) => id.startsWith("automations"))).toEqual(["automations-goal", "automations-goals"]);
  expect(chatMenuItems.entries().find((entry) => entry.id === "automations-routine")?.label).toBe("Hide routine updates");
  const tools = messageRenderers.entries().flatMap((entry) => "tool" in entry ? [entry.tool] : []);
  expect(tools).toEqual(expect.arrayContaining(["trigger", "delete_trigger", "check_back", "wait_until"]));
  expect(tools).not.toContain("trigger_info");
  expect(tools).not.toContain("list_waits");

  // Automations live behind the Workspace page and Cmd+K, and the sidebar's "+" offers a new one.
  expect(workspaceEntries.entries().find((entry) => entry.id === "automations")!.label()).toBe("Automations");
  expect(newItems.entries().find((entry) => entry.id === "automation")!.label()).toBe("New automation");
  const trigger = messageRenderers.entries().find((entry) => "tool" in entry && entry.tool === "trigger")!;
  const turn: Turn = { id: "run", index: 0, events: [] };
  const running = "tool" in trigger ? renderToStaticMarkup(<>{trigger.render({ tool: { name: "trigger", args: {}, output: "", done: false, error: false }, toolId: "t", turn, running: true, view })}</>) : "";
  expect(running).toContain("Setting up...");
});
