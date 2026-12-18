import { describe, expect, it } from "vitest";
import { cleanText, formatEntry, isExpired, loadable, parseEntry, tidy, words } from "./memory-entries.js";
import { revert, topicSlug } from "./memory-store.js";

describe("memory entries", () => {
  it("parses and formats one dated fact per line with until, by and pinned", () => {
    const line = formatEntry({ date: "2026-12-17", text: "Prefers short answers", until: "2027-01-31", by: "Nova", pinned: true });
    expect(line).toBe("- 2026-12-17 · Prefers short answers · until 2027-01-31 · by Nova · pinned");
    expect(parseEntry(line)).toEqual({ line, date: "2026-12-17", text: "Prefers short answers", until: "2027-01-31", by: "Nova", pinned: true });
    expect(parseEntry("# Notes")).toBeNull();
    expect(parseEntry("- 2026-12-17 · Uses the until keyword · loosely")).toMatchObject({ text: "Uses the until keyword · loosely" });
  });

  it("keeps a fact on one redacted, capped line", () => {
    expect(cleanText("  my key is xpl_abcdef123456\nand · more ")).toBe("my key is [redacted] and , more");
    expect(cleanText("x".repeat(1500))).toHaveLength(1000);
  });

  it("loads within both limits, leaves out expired facts and puts pinned ones first", () => {
    const text = ["- 2026-01-01 · old", "- 2026-01-02 · temporary · until 2026-01-03", "- 2026-01-04 · key fact · pinned", "hand written"].join("\n");
    const result = loadable(text, "2026-02-01", { maxChars: 1000 });
    expect(result.text.split("\n")).toEqual(["- 2026-01-04 · key fact · pinned", "- 2026-01-01 · old", "hand written"]);
    expect(result.expired).toBe(1);
    expect(isExpired(parseEntry("- 2026-01-02 · t · until 2026-01-03"), "2026-01-03")).toBe(false);
    const cut = loadable(Array.from({ length: 10 }, (_, i) => `- 2026-01-0${i % 9 + 1} · fact ${i}`).join("\n"), "2026-01-01", { maxChars: 1000, maxLines: 4 });
    expect(cut).toMatchObject({ loadedLines: 4, cutLines: 6, lines: 10 });
  });

  it("tidies: archives expired facts and merges duplicates, keeping the newest and hand-written lines", () => {
    const text = ["# Mine", "- 2026-01-01 · Likes tea", "- 2026-01-05 · likes tea", "- 2026-01-02 · Trip · until 2026-01-03"].join("\n");
    expect(tidy(text, "2026-02-01")).toEqual({ kept: "# Mine\n- 2026-01-05 · likes tea\n", archived: ["- 2026-01-02 · Trip · until 2026-01-03"], merged: 1 });
  });

  it("splits search words, keeping c++ and eu-west-1 whole", () => {
    expect(words("Deploy to eu-west-1 in C++, don't")).toEqual(["deploy", "eu-west-1", "c++", "don't"]);
  });

  it("names topics and reverts one change while keeping later lines", () => {
    expect(topicSlug("Clients 2027")).toBe("clients-2027");
    expect(topicSlug("../etc")).toBeNull();
    const change = { before: "a\nb\n", after: "a\nb\nc\n" };
    expect(revert(change, "a\nb\nc\nd\n")).toEqual({ text: "a\nb\nd\n" });
    expect(revert(change, "a\nb\nd\n")).toBeNull();
    expect(revert({ before: "a\nb\n", after: "a\n" }, "a\nz\n")).toEqual({ text: "a\nb\nz\n" });
    expect(revert({ before: null, after: "x\n" }, "x\n")).toEqual({ text: null });
    expect(revert({ before: "x\n", after: null }, null)).toEqual({ text: "x\n" });
  });
});
