import { describe, expect, it } from "vitest";
import { EMPTY_QUERY_BOTS, flatten, groupCaps, matchScore, moveHighlight, rankEntries, type PaletteEntry, foldChildren } from "./rank.js";

describe("palette matching", () => {
  it("ranks a prefix over a word start over words anywhere over letters in order", () => {
    const prefix = matchScore("Research helper", "res")!;
    const word = matchScore("Deep research", "res")!;
    const words = matchScore("Code reviewer", "view code")!;
    const letters = matchScore("Release notes", "rlnt")!;
    expect(prefix).toBeGreaterThan(word);
    expect(word).toBeGreaterThan(words);
    expect(words).toBeGreaterThan(letters);
    expect(letters).toBeGreaterThan(0);
  });

  it("is case-insensitive and rejects non-matches", () => {
    expect(matchScore("Writer", "WRI")).not.toBeNull();
    expect(matchScore("Writer", "xyz")).toBeNull();
    expect(matchScore("Writer", "  ")).toBe(0);
  });
});

const entry = (id: string, group: PaletteEntry["group"], label: string, extra: Partial<PaletteEntry> = {}): PaletteEntry => ({ id, group, label, ...extra });

describe("palette ranking", () => {
  const entries: PaletteEntry[] = [
    entry("ada", "Bots", "Ada", { keywords: ["Researcher"], recency: 10 }),
    entry("lin", "Bots", "Lin", { keywords: ["Writer"], recency: 30 }),
    entry("max", "Bots", "Max", { pinned: true, recency: 1 }),
    entry("team", "Channels", "Launch team"),
    entry("thread", "Conversations", "Launch notes", { queryOnly: true, keywords: ["Lin"] }),
    entry("new-bot", "Commands", "New bot"),
    entry("theme", "Commands", "Toggle light/dark", { keywords: ["theme"] }),
  ];

  it("shows pinned then recent bots, then commands, for an empty query", () => {
    const sections = rankEntries(entries, "");
    expect(sections.map((section) => section.group)).toEqual(["Bots", "Commands"]);
    expect(sections[0]!.items.map((item) => item.id)).toEqual(["max", "lin", "ada"]);
  });

  it("caps the empty-query bots", () => {
    const many = Array.from({ length: 9 }, (_, index) => entry(`b${index}`, "Bots", `Bot ${index}`));
    expect(rankEntries(many, "")[0]!.items).toHaveLength(EMPTY_QUERY_BOTS);
  });

  it("filters every group in its fixed order, best match first", () => {
    const sections = rankEntries(entries, "launch");
    expect(sections.map((section) => section.group)).toEqual(["Channels", "Conversations"]);
    expect(flatten(rankEntries(entries, "lin")).map((item) => item.id)).toEqual(["lin", "thread"]);
  });

  it("finds entries by keyword below their label", () => {
    expect(flatten(rankEntries(entries, "theme")).map((item) => item.id)).toEqual(["theme"]);
    expect(flatten(rankEntries(entries, "research")).map((item) => item.id)).toEqual(["ada"]);
  });

  it("caps each group and returns nothing for no match", () => {
    const many = Array.from({ length: 20 }, (_, index) => entry(`c${index}`, "Conversations", `Notes ${index}`));
    expect(rankEntries(many, "notes")[0]!.items).toHaveLength(groupCaps.Conversations);
    expect(rankEntries(entries, "qqq")).toEqual([]);
  });

  it("keeps message hits in their order, unscored, before the commands, capped at 12", () => {
    const hits = Array.from({ length: 15 }, (_, index) => entry(`m${index}`, "Messages", `Hit ${index}`, { matched: true, queryOnly: true }));
    const sections = rankEntries([...entries, ...hits], "theme");
    expect(sections.map((section) => section.group)).toEqual(["Messages", "Commands"]);
    expect(sections[0]!.items.map((item) => item.id)).toEqual(hits.slice(0, groupCaps.Messages).map((item) => item.id));
    expect(groupCaps.Messages).toBe(12);
    expect(rankEntries(hits, "").map((section) => section.group)).toEqual([]);
  });

  it("moves the highlight with wrapping", () => {
    expect(moveHighlight(0, 3, 1)).toBe(1);
    expect(moveHighlight(2, 3, 1)).toBe(0);
    expect(moveHighlight(0, 3, -1)).toBe(2);
    expect(moveHighlight(-1, 3, -1)).toBe(2);
    expect(moveHighlight(0, 0, 1)).toBe(-1);
  });
});

describe("foldChildren", () => {
  const parent = { id: "command:bot-settings", group: "Commands" as const, label: "Open settings for Nova" };
  const voice = { id: "command:voice", group: "Commands" as const, label: "Nova settings: Voice", parent: parent.id };
  const skills = { id: "command:skills", group: "Commands" as const, label: "Nova settings: Skills", parent: parent.id };
  const other = { id: "command:theme", group: "Commands" as const, label: "Switch theme" };
  const all = [parent, voice, skills, other];

  it("folds two or more parts under their parent, counting them", () => {
    const { sections, folded } = foldChildren([{ group: "Commands", items: [voice, other, skills] }], all, new Set());
    expect(sections[0]!.items.map((item) => item.id)).toEqual([parent.id, other.id]);
    expect(folded.get(parent.id)).toBe(2);
  });
  it("lists the parts right under an expanded parent", () => {
    const { sections, folded } = foldChildren([{ group: "Commands", items: [parent, other, voice, skills] }], all, new Set([parent.id]));
    expect(sections[0]!.items.map((item) => item.id)).toEqual([parent.id, voice.id, skills.id, other.id]);
    expect(folded.size).toBe(0);
  });
  it("leaves one part as a plain row", () => {
    const { sections } = foldChildren([{ group: "Commands", items: [voice, other] }], all, new Set());
    expect(sections[0]!.items.map((item) => item.id)).toEqual([voice.id, other.id]);
  });
});
