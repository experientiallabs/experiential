/** Pure text helpers of the Crew message box: list continuation, and what the caret is typing. */
import { t } from "../locales/use-locale.js";

export interface Edit { value: string; caret: number }

const BULLET = /^(\s*)([-*+]|\d+[.)])(\s+)(\[[ xX]\]\s+)?(.*)$/;

/**
 * Enter inside a Markdown list item continues the list ("- ", "1." counting up, "- [ ] "); Enter on
 * an empty item ends the list. Null when the caret's line is not a list item.
 */
export function continueList(value: string, caret: number): Edit | null {
  const lineStart = value.lastIndexOf("\n", caret - 1) + 1;
  const lineEnd = value.indexOf("\n", caret) === -1 ? value.length : value.indexOf("\n", caret);
  const line = value.slice(lineStart, lineEnd);
  const match = BULLET.exec(line);
  if (!match || caret < lineStart + match[1]!.length + match[2]!.length) return null;
  const [, indent, marker, space, box, rest] = match;
  if (!rest!.trim() && caret === lineEnd) {
    // An empty item ends the list: remove its marker.
    return { value: value.slice(0, lineStart) + value.slice(lineEnd), caret: lineStart };
  }
  const numbered = /^(\d+)([.)])$/.exec(marker!);
  const next = numbered ? `${Number(numbered[1]) + 1}${numbered[2]}` : marker!;
  const insert = `\n${indent}${next}${space}${box ? "[ ] " : ""}`;
  return { value: value.slice(0, caret) + insert + value.slice(caret), caret: caret + insert.length };
}

/** Tab / Shift+Tab on a list item indents or outdents it by two spaces. Null off a list item. */
export function indentList(value: string, caret: number, outdent: boolean): Edit | null {
  const lineStart = value.lastIndexOf("\n", caret - 1) + 1;
  const lineEnd = value.indexOf("\n", caret) === -1 ? value.length : value.indexOf("\n", caret);
  if (!BULLET.test(value.slice(lineStart, lineEnd))) return null;
  if (outdent) {
    const spaces = /^ {1,2}/.exec(value.slice(lineStart))?.[0].length ?? 0;
    if (!spaces) return { value, caret };
    return { value: value.slice(0, lineStart) + value.slice(lineStart + spaces), caret: caret - spaces };
  }
  return { value: `${value.slice(0, lineStart)}  ${value.slice(lineStart)}`, caret: caret + 2 };
}

/** The `/command`, `@name` or `#thread` the caret is typing, with where it starts. */
export type Trigger = { kind: "slash" | "mention" | "thread"; query: string; start: number; atStart: boolean };

export function triggerAt(value: string, caret: number): Trigger | null {
  const before = value.slice(0, caret);
  const match = /(^|\s)([/@#])([\p{L}\p{N}_.-]*)$/u.exec(before);
  if (!match) return null;
  const start = before.length - match[2]!.length - match[3]!.length;
  return { kind: match[2] === "/" ? "slash" : match[2] === "#" ? "thread" : "mention", query: match[3]!, start, atStart: start === 0 };
}

/** Replaces the trigger with `text` and a space. */
export function applyTrigger(value: string, trigger: Trigger, caret: number, text: string): Edit {
  const next = `${value.slice(0, trigger.start)}${text} ${value.slice(caret).replace(/^ /, "")}`;
  return { value: next, caret: trigger.start + text.length + 1 };
}

/** A paste this long (characters or lines) becomes an attached file. */
export function isLongPaste(text: string): boolean {
  return text.length >= 900 || text.split("\n").length >= 12;
}

export function sizeLabel(bytes: number): string {
  if (bytes < 1024) return t("chatui.size.b", { n: String(bytes) });
  if (bytes < 1024 * 1024) return t("chatui.size.kb", { n: (bytes / 1024).toFixed(bytes < 10 * 1024 ? 1 : 0) });
  return t("chatui.size.mb", { n: (bytes / 1024 / 1024).toFixed(1) });
}
