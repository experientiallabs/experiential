import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CrewBot, DesktopState, RunEvent, Turn } from "../../../shared.js";
import { buildDraft } from "../../../main/crew/workflows/draft.js";
import { turnEvents } from "../../../main/crew/workflows/testing.js";
import type { CrewView } from "../slots/types.js";
import { countLine, stepDetail, toggleKept } from "./DraftDialog.js";
import { runToken } from "./RunCard.js";
import { botFields } from "../../../crew-bot.fixture.js";

const bot: CrewBot = { id: "b", name: "Scout", role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false,
  unread: false, conversationId: "c", createdAt: 0, ...botFields(), extensions: {} };
const view = { roster: { bots: [bot], channels: [] }, state: {} as DesktopState, selected: { kind: "bot", id: "b" }, bot, conversationId: "c", turns: [], reviews: [],
  activity: () => ({ working: false, queued: false, awaitingApproval: false, unread: false }), select: vi.fn(), refresh: vi.fn(), report: vi.fn(), insert: vi.fn(), openSettings: vi.fn(), confirm: vi.fn(async () => true) } satisfies CrewView;

beforeEach(() => { vi.stubGlobal("window", { desktop: { crew: { invoke: vi.fn(async () => new Promise(() => {})) }, onEvent: () => () => {} } }); });
afterEach(() => { vi.unstubAllGlobals(); });

const turnOf = (events: RunEvent[]): Turn => ({ id: "t", index: 0, events });
const startOf = (events: RunEvent[]) => events[0] as Extract<RunEvent, { type: "run_start" }>;

it("registers its entry points and offers to save a finished run worth saving", async () => {
  await import("../features/workflows.js");
  const { workspaceEntries } = await import("../slots/workspace.js");
  const { messageRenderers } = await import("../slots/messages.js");
  const { profileTabs } = await import("../slots/profile-tabs.js");
  const { overlays } = await import("../slots/overlays.js");
  for (const slot of [workspaceEntries, profileTabs, overlays]) expect(slot.entries().some((entry) => entry.id === "workflows")).toBe(true);
  const tools = messageRenderers.entries().flatMap((entry) => "tool" in entry ? [entry.tool] : []);
  expect(tools).toEqual(expect.arrayContaining(["run_workflow", "workflow_edit"]));

  const { CaptureCard, captureOffered, openCapture } = await import("./CaptureCard.js");
  const worth = turnEvents("Build it", [{ name: "bash", args: { command: "npm run build" } }, { name: "write", args: { path: "notes.md", content: "x" } }]);
  // Nothing under the turn until the message menu's "Save as workflow" asks for the card.
  expect(captureOffered(turnOf(worth), false, true)).toBe(true);
  expect(renderToStaticMarkup(<CaptureCard event={startOf(worth)} turn={turnOf(worth)} running={false} view={view} />)).toBe("");
  openCapture("c", startOf(worth).runId);
  const html = renderToStaticMarkup(<CaptureCard event={startOf(worth)} turn={turnOf(worth)} running={false} view={view} />);
  expect(html).toContain("2 steps");
  expect(html).toContain("Save as workflow");
  const small = turnEvents("Look", [{ name: "bash", args: { command: "npm run build" } }]);
  expect(captureOffered(turnOf(small), false, true)).toBe(false);
  const used = turnEvents("/ship", [{ name: "run_workflow", args: { name: "ship" } }, { name: "bash", args: { command: "a" } }, { name: "bash", args: { command: "b" } }]);
  expect(captureOffered(turnOf(used), false, true)).toBe(false);
  // Never while the bot works: no pill, no menu entry.
  expect(captureOffered(turnOf(worth), true, true)).toBe(false);
  expect(renderToStaticMarkup(<CaptureCard event={startOf(worth)} turn={turnOf(worth)} running view={view} />)).toBe("");
});

it("keeps dependents with the step they need, and words the count", () => {
  const draft = buildDraft(turnEvents("x", [{ name: "write", args: { path: "plan.md", content: "a" } }, { name: "bash", args: { command: "cat plan.md && make" } }, { name: "bash", args: { command: "deploy" } }]), { bots: [] });
  const dropped = toggleKept(draft.steps, new Set(), "s1");
  expect([...dropped]).toEqual(["s1", "s2"]);
  expect([...toggleKept(draft.steps, dropped, "s2")]).toEqual([]);
  expect(countLine([{}, { judgement: true }])).toBe("2 steps · 1 exact, 1 by judgement");
  expect(countLine([{}])).toBe("1 step · repeats exactly");
  expect(stepDetail({ id: "s1", label: "x", kind: "browser", url: { $arg: "site" } })).toBe("{site}");
});

it("finds a run's token from its resume argument or its result", () => {
  expect(runToken({ args: { resume: "wr-abc123" }, output: "" })).toBe("wr-abc123");
  expect(runToken({ args: { name: "ship" }, output: 'Run wr-0011aabbcc of "ship" with x. Do these' })).toBe("wr-0011aabbcc");
  expect(runToken({ args: {}, output: "There is no saved workflow" })).toBeNull();
});
