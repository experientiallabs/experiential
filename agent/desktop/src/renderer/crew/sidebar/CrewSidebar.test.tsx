import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CrewBot, DesktopState } from "../../../shared.js";
import { CrewShellContext, type CrewChatStatus, type CrewShell } from "../shell.js";
import { CrewPlaceContext, type CrewPlaceState } from "../places/context.js";

const places = { place: "all", shown: "all", setPlace: () => {}, refresh: () => {}, railShown: true, setRailShown: () => {},
  places: { together: false, places: [{ id: "private", kind: "private", path: null, name: "Private", color: null }] } } as unknown as CrewPlaceState;
import type { CrewView } from "../slots/types.js";
import { CrewViewContext } from "../view.js";
import { CrewSidebar } from "./CrewSidebar.js";
import { setDiscoveryForTests } from "../discovery/store.js";
import type { DiscoveryView } from "../../../main/crew-features/discovery.js";

const idle: CrewChatStatus = { working: false, queued: false, awaitingApproval: false, unread: false, paused: false, archived: false, failed: false, step: null, waiting: 0, updatedAt: null };
const bot = (id: string, name: string, extra: Partial<CrewBot> = {}): CrewBot => ({
  id, name, role: "", personality: "", model: "m", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, paused: false,
  archivedAt: null, conversationId: `${id}-main`, threads: [], createdAt: 0, extensions: {}, folders: [], threadMeta: {},
  settings: { reasoningEffort: null, fallbackModels: [], threadLimit: null, replyStyle: "default", approval: { level: "ask", allowlist: [] }, folder: { kind: "private" }, checkWork: { enabled: false, checker: "model", model: null }, keepWarm: "default" }, ...extra,
});

beforeEach(() => { vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {} }); });
afterEach(() => { vi.unstubAllGlobals(); setDiscoveryForTests(null); });

const discovery = (change: Partial<DiscoveryView>): DiscoveryView => ({ version: 1, showAll: false, unlocked: {}, nudges: {}, dismissedNext: [], hintsOff: false, ...change });

it("renders pinned faces, rows in host order with their state, threads, and skips archived bots", () => {
  const bots = [bot("w", "Wren", { role: "Writer" }), bot("n", "Nova", { pinned: true, threads: ["t1"] }), bot("a", "Ash", { archivedAt: 1 })];
  const view = { roster: { bots, channels: [] }, state: { conversations: [{ id: "t1", title: "Pricing", workspace: "/", updatedAt: 0, runs: [] }] } as unknown as DesktopState,
    selected: { kind: "bot", id: "n", thread: "t1" }, conversationId: "t1", turns: [], reviews: [],
    activity: () => idle, select: vi.fn(), refresh: vi.fn(), report: vi.fn(), insert: vi.fn(), openSettings: vi.fn(), confirm: vi.fn(async () => true) } satisfies CrewView;
  const shell = { status: (chat) => chat.id === "n" && !chat.thread ? { ...idle, working: true, step: "Running a command" } : idle, renaming: null } as Partial<CrewShell> as CrewShell;
  const html = renderToStaticMarkup(<CrewViewContext.Provider value={view}><CrewShellContext.Provider value={shell}><CrewPlaceContext.Provider value={places}><CrewSidebar /></CrewPlaceContext.Provider></CrewShellContext.Provider></CrewViewContext.Provider>);
  expect(html).toContain('aria-label="Crew"');
  expect(html).toContain('aria-label="Pinned: Nova"');
  expect(html.indexOf('aria-label="Wren"')).toBeLessThan(html.indexOf('aria-label="Nova, working"'));
  expect(html).toContain("Running a command");
  expect(html).toContain("Writer");
  expect(html).toContain('aria-label="Pricing"');
  expect(html).not.toContain("Ash");
});

it("shows only sections with something in them, no helper sentences, and one Workspace row", () => {
  const view = { roster: { bots: [bot("n", "Nova")], channels: [] }, state: { conversations: [] } as unknown as DesktopState,
    selected: null, conversationId: null, turns: [], reviews: [],
    activity: () => idle, select: vi.fn(), refresh: vi.fn(), report: vi.fn(), insert: vi.fn(), openSettings: vi.fn(), confirm: vi.fn(async () => true) } satisfies CrewView;
  const shell = { status: () => idle, renaming: null } as Partial<CrewShell> as CrewShell;
  const html = renderToStaticMarkup(<CrewViewContext.Provider value={view}><CrewShellContext.Provider value={shell}><CrewPlaceContext.Provider value={places}><CrewSidebar /></CrewPlaceContext.Provider></CrewShellContext.Provider></CrewViewContext.Provider>);
  expect(html).toContain('aria-label="Bots"');
  // No channel yet: no Channels section and no sentence about it; the "+" menu makes the first one.
  expect(html).not.toContain('aria-label="Channels"');
  expect(html).not.toContain("crew-sb-empty");
  expect(html.match(/aria-label="New"/g)?.length).toBe(1);
  // The Workspace row waits for a page that has something to show (discovery); Show all features shows it.
  expect(html).not.toContain(">Workspace</button>");
  setDiscoveryForTests(discovery({ unlocked: { files: "2026-12-22T00:00:00.000Z" } }));
  const reached = renderToStaticMarkup(<CrewViewContext.Provider value={view}><CrewShellContext.Provider value={shell}><CrewPlaceContext.Provider value={places}><CrewSidebar /></CrewPlaceContext.Provider></CrewShellContext.Provider></CrewViewContext.Provider>);
  expect(reached.match(/>Workspace<\/button>/g)?.length).toBe(1);
  setDiscoveryForTests(discovery({ showAll: true }));
  expect(renderToStaticMarkup(<CrewViewContext.Provider value={view}><CrewShellContext.Provider value={shell}><CrewPlaceContext.Provider value={places}><CrewSidebar /></CrewPlaceContext.Provider></CrewShellContext.Provider></CrewViewContext.Provider>)).toContain(">Workspace</button>");
});
