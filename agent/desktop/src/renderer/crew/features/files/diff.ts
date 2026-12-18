/** A line diff for the changes view: longest common subsequence, bounded so a huge file cannot stall the window. */

export type DiffLine = { kind: "same" | "added" | "removed"; text: string; before?: number; after?: number };
export const MAX_DIFF_LINES = 3000;

const lines = (text: string) => text.replace(/\n$/, "").split("\n");

/** The lines of `after` against `before`, in order; null when either side is past the limit. */
export function diffLines(before: string, after: string): DiffLine[] | null {
  const a = before === "" ? [] : lines(before), b = after === "" ? [] : lines(after);
  // Equal heads and tails need no table.
  let head = 0;
  while (head < a.length && head < b.length && a[head] === b[head]) head += 1;
  let tail = 0;
  while (tail < a.length - head && tail < b.length - head && a[a.length - 1 - tail] === b[b.length - 1 - tail]) tail += 1;
  const midA = a.slice(head, a.length - tail), midB = b.slice(head, b.length - tail);
  if (midA.length > MAX_DIFF_LINES || midB.length > MAX_DIFF_LINES || midA.length * midB.length > 4_000_000) return null;
  const width = midB.length + 1;
  const table = new Uint32Array((midA.length + 1) * width);
  for (let i = midA.length - 1; i >= 0; i -= 1) {
    for (let j = midB.length - 1; j >= 0; j -= 1) {
      table[i * width + j] = midA[i] === midB[j] ? table[(i + 1) * width + j + 1]! + 1 : Math.max(table[(i + 1) * width + j]!, table[i * width + j + 1]!);
    }
  }
  const out: DiffLine[] = [];
  for (let k = 0; k < head; k += 1) out.push({ kind: "same", text: a[k]!, before: k + 1, after: k + 1 });
  let i = 0, j = 0;
  while (i < midA.length || j < midB.length) {
    if (i < midA.length && j < midB.length && midA[i] === midB[j]) { out.push({ kind: "same", text: midA[i]!, before: head + i + 1, after: head + j + 1 }); i += 1; j += 1; }
    else if (i < midA.length && (j === midB.length || table[(i + 1) * width + j]! >= table[i * width + j + 1]!)) { out.push({ kind: "removed", text: midA[i]!, before: head + i + 1 }); i += 1; }
    else { out.push({ kind: "added", text: midB[j]!, after: head + j + 1 }); j += 1; }
  }
  for (let k = 0; k < tail; k += 1) out.push({ kind: "same", text: a[a.length - tail + k]!, before: a.length - tail + k + 1, after: b.length - tail + k + 1 });
  return out;
}

/** Unchanged runs longer than `context * 2` fold to their edges; null entries mark a fold. */
export function foldUnchanged(diff: DiffLine[], context = 3): (DiffLine | { fold: number })[] {
  const out: (DiffLine | { fold: number })[] = [];
  for (let index = 0; index < diff.length;) {
    if (diff[index]!.kind !== "same") { out.push(diff[index]!); index += 1; continue; }
    let end = index;
    while (end < diff.length && diff[end]!.kind === "same") end += 1;
    const run = diff.slice(index, end);
    const keepHead = index === 0 ? 0 : context, keepTail = end === diff.length ? 0 : context;
    if (run.length > keepHead + keepTail + 1) {
      out.push(...run.slice(0, keepHead), { fold: run.length - keepHead - keepTail }, ...run.slice(run.length - keepTail));
    } else out.push(...run);
    index = end;
  }
  return out;
}
