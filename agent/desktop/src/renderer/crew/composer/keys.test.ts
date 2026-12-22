import { describe, expect, it } from "vitest";
import { applyTrigger, continueList, indentList, isLongPaste, sizeLabel, triggerAt } from "./keys.js";

/** Runs `fn` with the caret where `|` is, and returns the result with `|` at the new caret. */
const at = (marked: string, fn: (value: string, caret: number) => { value: string; caret: number } | null) => {
  const caret = marked.indexOf("|");
  const result = fn(marked.replace("|", ""), caret);
  return result && `${result.value.slice(0, result.caret)}|${result.value.slice(result.caret)}`;
};

describe("continueList", () => {
  it("continues bullets, keeping indent and marker", () => {
    expect(at("- milk|", continueList)).toBe("- milk\n- |");
    expect(at("  * eggs|", continueList)).toBe("  * eggs\n  * |");
    expect(at("intro\n+ one|\nafter", continueList)).toBe("intro\n+ one\n+ |\nafter");
  });
  it("counts numbered items up", () => {
    expect(at("1. first|", continueList)).toBe("1. first\n2. |");
    expect(at("9) ninth|", continueList)).toBe("9) ninth\n10) |");
  });
  it("continues checkboxes unchecked", () => {
    expect(at("- [x] done|", continueList)).toBe("- [x] done\n- [ ] |");
    expect(at("- [ ] todo|", continueList)).toBe("- [ ] todo\n- [ ] |");
  });
  it("splits an item when the caret is mid-line", () => {
    expect(at("- ab|cd", continueList)).toBe("- ab\n- |cd");
  });
  it("ends the list on an empty item", () => {
    expect(at("- one\n- |", continueList)).toBe("- one\n|");
    expect(at("1. one\n2. |", continueList)).toBe("1. one\n|");
  });
  it("ignores lines that are not list items, and a caret inside the marker", () => {
    expect(continueList("plain text", 5)).toBeNull();
    expect(continueList("-no space", 9)).toBeNull();
    expect(continueList("  - item", 1)).toBeNull();
  });
});

describe("indentList", () => {
  it("indents and outdents a list item by two spaces", () => {
    expect(at("- it|em", (v, c) => indentList(v, c, false))).toBe("  - it|em");
    expect(at("a\n    - it|em", (v, c) => indentList(v, c, true))).toBe("a\n  - it|em");
    expect(at("- it|em", (v, c) => indentList(v, c, true))).toBe("- it|em");
  });
  it("leaves other lines to the browser", () => {
    expect(indentList("text", 2, false)).toBeNull();
  });
});

describe("triggerAt", () => {
  it("finds a slash command at the start or after a space", () => {
    expect(triggerAt("/sum", 4)).toEqual({ kind: "slash", query: "sum", start: 0, atStart: true });
    expect(triggerAt("please /sum", 11)).toEqual({ kind: "slash", query: "sum", start: 7, atStart: false });
    expect(triggerAt("/", 1)).toEqual({ kind: "slash", query: "", start: 0, atStart: true });
  });
  it("finds a thread reference after #", () => {
    expect(triggerAt("see #pri", 8)).toEqual({ kind: "thread", query: "pri", start: 4, atStart: false });
    expect(triggerAt("# heading", 9)).toBeNull();
  });
  it("finds a mention", () => {
    expect(triggerAt("hey @no", 7)).toEqual({ kind: "mention", query: "no", start: 4, atStart: false });
    expect(triggerAt("@Zoë", 4)).toEqual({ kind: "mention", query: "Zoë", start: 0, atStart: true });
  });
  it("ignores a slash or at sign inside a word, and text after a space", () => {
    expect(triggerAt("a/b", 3)).toBeNull();
    expect(triggerAt("me@site", 7)).toBeNull();
    expect(triggerAt("/sum it", 7)).toBeNull();
    // Only the text before the caret counts.
    expect(triggerAt("/sum it", 4)).toMatchObject({ query: "sum" });
  });
});

it("applyTrigger replaces the trigger with the choice and one space", () => {
  const value = "ask @no about it";
  const trigger = triggerAt(value, 7)!;
  expect(applyTrigger(value, trigger, 7, "@Nova")).toEqual({ value: "ask @Nova about it", caret: 10 });
  expect(applyTrigger("/su", triggerAt("/su", 3)!, 3, "/summarize")).toEqual({ value: "/summarize ", caret: 11 });
});

it("isLongPaste: 900 characters or 12 lines", () => {
  expect(isLongPaste("x".repeat(899))).toBe(false);
  expect(isLongPaste("x".repeat(900))).toBe(true);
  expect(isLongPaste("\n".repeat(10))).toBe(false);
  expect(isLongPaste("\n".repeat(11))).toBe(true);
});

it("sizeLabel", () => {
  expect(sizeLabel(0)).toBe("0 B");
  expect(sizeLabel(1023)).toBe("1023 B");
  expect(sizeLabel(1536)).toBe("1.5 KB");
  expect(sizeLabel(50 * 1024)).toBe("50 KB");
  expect(sizeLabel(3.25 * 1024 * 1024)).toBe("3.3 MB");
});
