/**
 * The tasks of one subagent call that repeat an earlier task of the same call: the same task text
 * (case, spacing and punctuation aside) handed to the same named agent (a teammate). Only the first
 * runs. Unnamed tasks never repeat: several identical ones are parallel attempts the caller asked for. The runner
 * (tool.ts) and the desktop host (its hand-off records and cards) both read this, so a call's runs,
 * records and cards stay one to one.
 */

export interface RepeatableTask { task?: unknown; agent?: unknown }

/** A task's words for comparison: lowercase letters and digits, single spaces. */
export function taskKey(task: string): string {
  return task.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

/** For each task in order, the index of the earlier task it repeats, or null when it runs. */
export function repeatedTasks(tasks: readonly RepeatableTask[]): (number | null)[] {
  const first = new Map<string, number>();
  return tasks.map((entry, index) => {
    if (typeof entry?.task !== "string" || typeof entry.agent !== "string" || !entry.agent.trim()) return null;
    const key = `${entry.agent.trim().toLowerCase()}\n${taskKey(entry.task)}`;
    const earlier = first.get(key);
    if (earlier !== undefined) return earlier;
    first.set(key, index);
    return null;
  });
}

/** The tasks that run: each repeat dropped, the rest in order. */
export function withoutRepeats<T extends RepeatableTask>(tasks: readonly T[]): T[] {
  const repeats = repeatedTasks(tasks);
  return tasks.filter((_, index) => repeats[index] === null);
}
