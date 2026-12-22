import { expect, it } from "vitest";
import { anchorState, lineOf } from "./Comments.js";
import { highlightedLines, rowsCsv } from "./viewers.js";

it("splits highlighted code into lines that each stand alone", () => {
  expect(highlightedLines('<span class="hljs-comment">/* a\nb */</span>\nconst x;')).toEqual([
    '<span class="hljs-comment">/* a</span>', '<span class="hljs-comment">b */</span>', "const x;",
  ]);
});

it("finds a comment's words again: here, moved, or gone", () => {
  const text = "# Hello\n\nFirst draft of the plan.\n";
  expect(lineOf(text, "First draft")).toBe(3);
  expect(anchorState({ quote: "First draft", line: 3 }, text)).toEqual({ kind: "here" });
  expect(anchorState({ quote: "First draft", line: 3 }, `Intro\n${text}`)).toEqual({ kind: "moved", line: 4 });
  expect(anchorState({ quote: "First draft", line: 3 }, "# Hello\n\nFinal plan.\n")).toEqual({ kind: "gone" });
  expect(anchorState({ line: 3 }, text)).toBeNull();
});

it("copies a table as CSV", () => {
  expect(rowsCsv([["a", "b"], ["1,5", "x"]])).toBe('a,b\n"1,5",x');
});
