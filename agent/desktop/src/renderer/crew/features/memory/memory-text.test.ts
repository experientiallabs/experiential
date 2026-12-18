import { describe, expect, it } from "vitest";
import { readResult } from "./MemoryCard.js";
import { fileLabel, groupJournal, journalText } from "./MemoryJournal.js";

describe("memory renderer text", () => {
  it("reads a memory_update result into the card's label, fact and change", () => {
    expect(readResult("Saved to memory: - 2026-12-17 · Prefers tea · until 2027-01-01\n(change bot:3f2a-11:ab12cd34)"))
      .toEqual({ label: "Saved to memory", text: "Prefers tea", change: { owner: { kind: "bot", id: "3f2a-11" }, id: "ab12cd34" } });
    expect(readResult("Forgot from memory: - 2026-12-01 · A / - 2026-12-02 · B · by Nova")).toEqual({ label: "Forgot from memory", text: "A; B" });
    expect(readResult("Already in memory; nothing changed.")).toEqual({ label: "Already in memory", text: "" });
  });

  it("names files and changes the way a person reads them", () => {
    expect(fileLabel("topics/clients.md")).toBe("topic clients");
    expect(fileLabel("MEMORY.md", { "MEMORY.md": "team memory" })).toBe("team memory");
    const row = { id: "1", at: "", who: "Nova", source: "chat" as const, path: "MEMORY.md", added: 2, removed: 0, undoable: true, change: "edited" as const, addedLines: [], removedLines: [] };
    expect(journalText(row)).toBe("Nova added 2 lines to MEMORY.md");
    expect(journalText({ ...row, added: 1, removed: 1 })).toBe("Nova rewrote 1 line in MEMORY.md");
    expect(journalText({ ...row, change: "deleted", path: "topics/x.md" })).toBe("Nova deleted topic x");
  });

  it("folds consecutive same-kind changes into one journal line", () => {
    const row = { id: "1", at: "", who: "You", source: "panel" as const, path: "MEMORY.md", added: 1, removed: 0, undoable: true, change: "edited" as const, addedLines: ["a"], removedLines: [] };
    const groups = groupJournal([row, { ...row, id: "2", addedLines: ["b"] }, { ...row, id: "3", addedLines: ["c"] }, { ...row, id: "4", added: 0, removed: 1, addedLines: [], removedLines: ["x"] }]);
    expect(groups.map((group) => group.ids)).toEqual([["1", "2", "3"], ["4"]]);
    expect(journalText(groups[0]!.row)).toBe("You added 3 lines to MEMORY.md");
  });
});
