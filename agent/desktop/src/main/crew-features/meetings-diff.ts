/**
 * `what_changed`: a sentence-level comparison of two texts. Sentences only in the new text are
 * added, only in the old one removed; a sentence in both whose place in the order changed is moved.
 */

export interface SentenceDiff { added: string[]; removed: string[]; moved: string[]; unchanged: number }

/** Above this many sentences per side the order is not compared (only what was added or removed). */
export const ORDER_LIMIT = 2_000;

/** Splits text into sentences: at `.`, `!` or `?` followed by space, and at line breaks. List marks are kept. */
export function sentences(text: string): string[] {
  return text.replace(/\r\n?/g, "\n").split(/\n+|(?<=[.!?])\s+(?=\S)/).map((part) => part.replace(/\s+/g, " ").trim()).filter(Boolean);
}

/** The longest common subsequence of two lists, as a keep-mark per item of each. */
function common(a: string[], b: string[]): { keepA: boolean[]; keepB: boolean[] } {
  const width = b.length + 1;
  const table = new Uint16Array((a.length + 1) * width);
  for (let i = a.length - 1; i >= 0; i -= 1) {
    for (let j = b.length - 1; j >= 0; j -= 1) {
      table[i * width + j] = a[i] === b[j] ? table[(i + 1) * width + j + 1]! + 1 : Math.max(table[(i + 1) * width + j]!, table[i * width + j + 1]!);
    }
  }
  const keepA = a.map(() => false);
  const keepB = b.map(() => false);
  for (let i = 0, j = 0; i < a.length && j < b.length;) {
    if (a[i] === b[j]) { keepA[i] = true; keepB[j] = true; i += 1; j += 1; }
    else if (table[(i + 1) * width + j]! >= table[i * width + j + 1]!) i += 1;
    else j += 1;
  }
  return { keepA, keepB };
}

/** Compares two texts sentence by sentence. */
export function diffSentences(before: string, after: string): SentenceDiff {
  const a = sentences(before);
  const b = sentences(after);
  if (a.length > ORDER_LIMIT || b.length > ORDER_LIMIT) {
    const left = new Map<string, number>();
    for (const sentence of a) left.set(sentence, (left.get(sentence) ?? 0) + 1);
    const added: string[] = [];
    let unchanged = 0;
    for (const sentence of b) {
      const count = left.get(sentence) ?? 0;
      if (count) { left.set(sentence, count - 1); unchanged += 1; } else added.push(sentence);
    }
    const removed = [...left].flatMap(([sentence, count]) => Array<string>(count).fill(sentence));
    return { added, removed, moved: [], unchanged };
  }
  const { keepA, keepB } = common(a, b);
  const gone = a.filter((_, at) => !keepA[at]);
  const fresh = b.filter((_, at) => !keepB[at]);
  // A sentence that left one place and arrived at another moved.
  const pool = new Map<string, number>();
  for (const sentence of gone) pool.set(sentence, (pool.get(sentence) ?? 0) + 1);
  const moved: string[] = [];
  const added: string[] = [];
  for (const sentence of fresh) {
    const count = pool.get(sentence) ?? 0;
    if (count) { pool.set(sentence, count - 1); moved.push(sentence); } else added.push(sentence);
  }
  const removed: string[] = [];
  const movedLeft = new Map<string, number>();
  for (const sentence of moved) movedLeft.set(sentence, (movedLeft.get(sentence) ?? 0) + 1);
  for (const sentence of gone) {
    const count = movedLeft.get(sentence) ?? 0;
    if (count) movedLeft.set(sentence, count - 1); else removed.push(sentence);
  }
  return { added, removed, moved, unchanged: keepA.filter(Boolean).length };
}

/** The diff as the tool's text answer. */
export function describeDiff(diff: SentenceDiff, labels: { before: string; after: string }): string {
  if (!diff.added.length && !diff.removed.length && !diff.moved.length) return `No changes between ${labels.before} and ${labels.after} (${diff.unchanged} sentences).`;
  const block = (title: string, mark: string, items: string[]) => items.length ? [`${title} (${items.length}):`, ...items.map((item) => `${mark} ${item}`)] : [];
  return [
    `${labels.before} -> ${labels.after}: ${diff.added.length} added, ${diff.removed.length} removed, ${diff.moved.length} moved, ${diff.unchanged} unchanged.`,
    ...block("Added", "+", diff.added), ...block("Removed", "-", diff.removed), ...block("Moved", "~", diff.moved),
  ].join("\n");
}
