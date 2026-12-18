import { describe, expect, it } from "vitest";
import { describeDiff, diffSentences, ORDER_LIMIT, sentences } from "./meetings-diff.js";

describe("what_changed", () => {
  it("splits sentences at punctuation and line breaks", () => {
    expect(sentences("One.  Two? Three!\n- four\r\n\nfive")).toEqual(["One.", "Two?", "Three!", "- four", "five"]);
  });

  it("finds added, removed and moved sentences", () => {
    const diff = diffSentences("A is first. B is second. C is third. D is gone.", "C is third. A is first. B is second. E is new.");
    expect(diff).toEqual({ added: ["E is new."], removed: ["D is gone."], moved: ["C is third."], unchanged: 2 });
    expect(describeDiff(diff, { before: "v1.md", after: "v2.md" })).toBe([
      "v1.md -> v2.md: 1 added, 1 removed, 1 moved, 2 unchanged.",
      "Added (1):", "+ E is new.", "Removed (1):", "- D is gone.", "Moved (1):", "~ C is third.",
    ].join("\n"));
  });

  it("says when nothing changed, ignoring spacing", () => {
    expect(describeDiff(diffSentences("Same  text. Here.", "Same text.\nHere."), { before: "a", after: "b" })).toBe("No changes between a and b (2 sentences).");
  });

  it("keeps duplicates straight and handles very long texts without the order", () => {
    expect(diffSentences("Yes. Yes. No.", "Yes. No.")).toEqual({ added: [], removed: ["Yes."], moved: [], unchanged: 2 });
    const many = Array.from({ length: ORDER_LIMIT + 5 }, (_, at) => `Line ${at}.`).join(" ");
    const diff = diffSentences(many, `${many} Extra.`);
    expect(diff).toEqual({ added: ["Extra."], removed: [], moved: [], unchanged: ORDER_LIMIT + 5 });
  });
});
