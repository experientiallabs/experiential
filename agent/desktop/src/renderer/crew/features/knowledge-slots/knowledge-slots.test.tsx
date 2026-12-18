import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { CrewChat, DesktopState } from "../../../../shared.js";
import { slashCommands } from "../../slots/slash.js";
import type { CrewView, SlashCommandItem } from "../../slots/types.js";
import { commentChips, addCommentChip } from "./chips.js";
import { nextHour, titleOf } from "./forms.js";
import { fileNameOf } from "./menu.js";
import { inputsHint } from "./slash.js";
import "./index.js";

const view = { roster: { bots: [], channels: [] }, state: {} as DesktopState, selected: null, conversationId: "c", turns: [], reviews: [],
  activity: () => ({ working: false, queued: false, awaitingApproval: false, unread: false }), select: vi.fn(), refresh: vi.fn(), report: vi.fn(), insert: vi.fn(), openSettings: vi.fn(), confirm: vi.fn(async () => true) } satisfies CrewView;
beforeEach(() => { vi.stubGlobal("window", { desktop: { crew: { invoke: vi.fn(async () => []) }, onEvent: () => () => {} } }); });
afterEach(() => vi.unstubAllGlobals());

it("names a saved reply after its first words and the day", () => {
  expect(fileNameOf("## Weekly numbers: revenue up *12%*", new Date(2026, 11, 18))).toBe("weekly-numbers-revenue-up-12-2026-12-18.md");
  expect(fileNameOf("!!!", new Date(2026, 0, 2))).toBe("reply-2026-01-02.md");
});

it("titles a card from the first line and picks the next full hour", () => {
  expect(titleOf("\n# Ship the report\nwith charts")).toBe("Ship the report");
  expect(titleOf("x".repeat(200))).toHaveLength(120);
  expect(nextHour(new Date(2026, 11, 18, 9, 41))).toBe("2026-12-18T10:00");
  expect(nextHour(new Date(2026, 11, 31, 23, 5))).toBe("2027-01-01T00:00");
});

it("shows a workflow's inputs as its hint", () => {
  expect(inputsHint([])).toBeUndefined();
  expect(inputsHint([{ name: "topic" }, { name: "audience" }])).toBe("Inputs: topic, audience");
});

it("offers /schedule in rooms only, refusing attachments", () => {
  const commands = (chat: CrewChat) => {
    const found: SlashCommandItem[] = [];
    function Probe() { for (const source of slashCommands.entries()) found.push(...source.use({ chat, view })); return null; }
    renderToStaticMarkup(<Probe />);
    return found;
  };
  expect(commands({ kind: "bot", id: "b" }).map((item) => item.name)).not.toContain("schedule");
  const schedule = commands({ kind: "channel", id: "room" }).find((item) => item.name === "schedule");
  expect(schedule?.description).toBe("Schedule a message for this room");
  expect(schedule?.refusesAttachments).toMatch(/can't carry attachments/);
  expect(schedule?.takesText).toBe(true);
});

it("keeps one chip per comment", () => {
  addCommentChip({ chatKey: "bot:b", commentId: "c1", label: "plan.md:4", text: "About plan.md, line 4: tighten" });
  addCommentChip({ chatKey: "bot:b", commentId: "c1", label: "plan.md:4", text: "About plan.md, line 4: tighten" });
  expect(commentChips().filter((chip) => chip.commentId === "c1")).toHaveLength(1);
});
