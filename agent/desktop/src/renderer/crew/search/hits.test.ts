import { describe, expect, it, vi } from "vitest";
import type { CrewRoster, CrewSearchHit } from "../../../shared.js";
import type { CrewView } from "../slots/types.js";
import { hitLabel, hitOwner, openHit, searchable, snippetParts, stepIndex, type SearchShell } from "./hits.js";

const hit = (extra: Partial<CrewSearchHit> = {}): CrewSearchHit => ({
  conversationId: "c", runId: "r", kind: "bot", snippet: "…the parser is fine…", match: [5, 11], at: 1, chat: { kind: "bot", id: "b" }, title: "Parser", ...extra,
});
const roster = { bots: [{ id: "b", name: "Wren" }], channels: [{ id: "x", name: "Launch" }] } as unknown as CrewRoster;

describe("message search helpers", () => {
  it("searches from two characters", () => {
    expect(searchable(" a ")).toBe(false);
    expect(searchable("ab")).toBe(true);
  });

  it("splits a snippet around its match, and marks nothing for a bad span", () => {
    expect(snippetParts(hit())).toEqual(["…the ", "parser", " is fine…"]);
    expect(snippetParts(hit({ match: [0, 0] }))).toEqual(["…the parser is fine…", "", ""]);
    expect(snippetParts(hit({ match: [3, 99] }))).toEqual(["…the parser is fine…", "", ""]);
  });

  it("finds the bot or channel a hit belongs to", () => {
    expect(hitOwner(hit({ chat: { kind: "bot", id: "b", thread: "t" } }), roster)).toMatchObject({ kind: "bot", bot: { name: "Wren" } });
    expect(hitOwner(hit({ chat: { kind: "channel", id: "x" } }), roster)).toMatchObject({ kind: "channel", channel: { name: "Launch" } });
    expect(hitOwner(hit({ chat: { kind: "bot", id: "gone" } }), roster)).toBeNull();
    expect(hitOwner(hit({ chat: null }), roster)).toBeNull();
  });

  it("labels a hit by name and title, without repeating the name", () => {
    expect(hitLabel("Wren", "Parser")).toBe("Wren · Parser");
    expect(hitLabel("Wren", " ")).toBe("Wren");
    expect(hitLabel("Wren", "Wren")).toBe("Wren");
  });

  it("steps through find results with wrapping", () => {
    expect(stepIndex(0, 3, 1)).toBe(1);
    expect(stepIndex(2, 3, 1)).toBe(0);
    expect(stepIndex(0, 3, -1)).toBe(2);
    expect(stepIndex(-1, 3, 1)).toBe(0);
    expect(stepIndex(0, 0, 1)).toBe(-1);
  });

  it("opens a hit's chat, then lands on it", () => {
    const calls: string[] = [];
    const view = { select: vi.fn(() => calls.push("select")) } as unknown as CrewView;
    const shell = { reveal: vi.fn(() => calls.push("reveal")) } as unknown as SearchShell;
    openHit(hit({ chat: { kind: "bot", id: "b", thread: "t" } }), view, shell);
    expect(view.select).toHaveBeenCalledWith({ kind: "bot", id: "b", thread: "t" });
    expect(calls).toEqual(["select", "reveal"]);
    expect(() => openHit(hit(), view, {} as SearchShell)).not.toThrow();
  });
});
