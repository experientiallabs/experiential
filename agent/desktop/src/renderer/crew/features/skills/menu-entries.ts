import type { MenuEntry } from "../../../ui/index.js";

/** One action of a skills menu; `separated` draws a separator before it. */
export interface SkillMenuAction { id: string; label: string; danger?: boolean; separated?: boolean; shortcut?: string; run(): void }

/** The shared Menu's entries for a list of actions, with a separator before each separated one. */
export function menuEntries(actions: readonly SkillMenuAction[]): MenuEntry[] {
  return actions.flatMap(({ separated, ...item }, index): MenuEntry[] => separated && index > 0 ? [{ kind: "separator", id: `separator-${item.id}` }, item] : [item]);
}
