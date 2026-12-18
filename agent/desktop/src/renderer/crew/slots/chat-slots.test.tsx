import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CrewBot, DesktopState, Turn } from "../../../shared.js";
import { SidePaneFrame } from "../chat/SidePaneFrame.js";
import { CrewComposer } from "../composer/CrewComposer.js";
import { messageMenuEntries, messageMenuItems } from "./message-menu.js";
import { closeSidePane, openSidePane, sidePaneOf, sidePanes } from "./side-panes.js";
import type { CrewView, MessageMenuProps } from "./types.js";
import { botFields } from "../../../crew-bot.fixture.js";

const bot: CrewBot = { id: "b", name: "Nova", role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false,
  unread: false, conversationId: "c", createdAt: 0, ...botFields(), extensions: {} };
const view = { roster: { bots: [bot], channels: [] }, state: {} as DesktopState, selected: { kind: "bot", id: "b" }, bot, conversationId: "c", turns: [], reviews: [],
  activity: () => ({ working: false, queued: false, awaitingApproval: false, unread: false }), select: vi.fn(), refresh: vi.fn(), report: vi.fn(), insert: vi.fn(), openSettings: vi.fn(), confirm: vi.fn(async () => true) } satisfies CrewView;
const turn: Turn = { id: "r", index: 0, events: [] };
const message = (side: "bot" | "user", text = "Hello"): MessageMenuProps => ({ side, turn, text, chat: { kind: "bot", id: "b" }, conversationId: "c", running: false, view });

beforeEach(() => { vi.stubGlobal("window", { desktop: { crew: { invoke: vi.fn(async () => []) }, onEvent: () => () => {} } }); });
afterEach(() => {
  for (const id of ["test-both", "test-bot", "test-hidden", "test-late"]) messageMenuItems.unregister(id);
  for (const id of ["test-pane", "other-pane"]) sidePanes.unregister(id);
  vi.unstubAllGlobals();
});

it("lists a message's menu entries by side, order and `hidden`", () => {
  messageMenuItems.register({ id: "test-late", order: 300, label: () => "Late", run: () => {} });
  messageMenuItems.register({ id: "test-both", label: () => "Both", run: () => {} });
  messageMenuItems.register({ id: "test-bot", appliesTo: ["bot"], label: (props) => `Bot ${props.text}`, run: () => {} });
  messageMenuItems.register({ id: "test-hidden", label: () => "Hidden", hidden: (props) => !props.text.trim(), run: () => {} });
  const ids = (props: MessageMenuProps) => messageMenuEntries(props).map((entry) => entry.id).filter((id) => id.startsWith("test-"));
  expect(ids(message("bot"))).toEqual(["test-both", "test-bot", "test-hidden", "test-late"]);
  expect(ids(message("user"))).toEqual(["test-both", "test-hidden", "test-late"]);
  expect(ids(message("user", "  "))).toEqual(["test-both", "test-late"]);
  expect(messageMenuEntries(message("bot")).find((entry) => entry.id === "test-bot")!.label(message("bot", "hi"))).toBe("Bot hi");
});

it("opens one pane per conversation, remembers it, and closes only the pane named", () => {
  sidePanes.register({ id: "test-pane", title: () => "Pane", render: () => null });
  sidePanes.register({ id: "other-pane", title: () => "Other", render: () => null });
  expect(() => openSidePane("a", "missing")).toThrow(/No side pane "missing"/);
  openSidePane("a", "test-pane", { path: "x.md" });
  openSidePane("b", "other-pane");
  expect(sidePaneOf("a")).toMatchObject({ id: "test-pane", payload: { path: "x.md" } });
  const first = sidePaneOf("a")!.nonce;
  openSidePane("a", "test-pane", { path: "y.md" });
  expect(sidePaneOf("a")!.nonce).toBeGreaterThan(first);
  closeSidePane("a", "other-pane");
  expect(sidePaneOf("a")?.id).toBe("test-pane");
  closeSidePane("a");
  expect(sidePaneOf("a")).toBeNull();
  expect(sidePaneOf("b")?.id).toBe("other-pane");
  closeSidePane("b");
  expect(sidePaneOf(null)).toBeNull();
});

it("frames a pane with its title, actions, a resize handle and a close button", () => {
  const html = renderToStaticMarkup(<SidePaneFrame pane={{ id: "test-pane", title: () => "notes.md", closeLabel: () => "Close preview", actions: () => <button>Open</button>, render: () => <p>Body</p> }}
    props={{ chat: { kind: "bot", id: "b" }, conversationId: "c", payload: null, view, close: () => {} }} />);
  expect(html).toContain("notes.md");
  expect(html).toContain('aria-label="Resize panel"');
  expect(html).toContain('aria-label="Close preview"');
  expect(html).toContain("<p>Body</p>");
  expect(html).toContain("Open");
});

it("draws feature chips beside the model chip, each with its take-out button", () => {
  const html = renderToStaticMarkup(<CrewComposer draftKey="test" conversationId="c" name="Nova" mentionable={[]} skills={[]} models={[]} botModel="m" modelName={(id) => id}
    connected working={false} running={false} blocked={null} queue={{ items: [], paused: false }} context={{ percent: null, tokens: 0, window: null }}
    send={async () => {}} stop={() => {}} editLast={() => false}
    command={{ startFresh: async () => {}, compact: async () => {}, fork: async () => {}, sideQuestion: async () => {}, openContext: () => {}, goal: async () => {}, prompt: async () => {}, busy: false, hasReply: false }}
    chips={[{ key: "k", label: "plan.md:4", text: "About plan.md, line 4: tighten this", remove: () => {} }]} />);
  expect(html).toContain("plan.md:4");
  expect(html).toContain('aria-label="Take plan.md:4 out of the message"');
  // A chip with text makes the empty box sendable.
  expect(html).toMatch(/aria-label="Send"(?![^>]*disabled)/);
});
