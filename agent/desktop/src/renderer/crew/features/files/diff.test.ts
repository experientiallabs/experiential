import { expect, it } from "vitest";
import { diffLines, foldUnchanged } from "./diff.js";

it("diffs lines and folds long unchanged runs", () => {
  const diff = diffLines("a\nb\nc\n", "a\nB\nc\nd\n")!;
  expect(diff.map((line) => `${line.kind[0]}${line.text}`)).toEqual(["sa", "rb", "aB", "sc", "ad"]);
  expect(diff[2]).toMatchObject({ after: 2 });
  const long = Array.from({ length: 20 }, (_value, index) => `line ${index}`).join("\n");
  const folded = foldUnchanged(diffLines(long, long.replace("line 10", "line ten"))!);
  expect(folded.filter((entry) => "fold" in entry)).toEqual([{ fold: 7 }, { fold: 6 }]);
  expect(diffLines("", "x")).toEqual([{ kind: "added", text: "x", after: 1 }]);
});
