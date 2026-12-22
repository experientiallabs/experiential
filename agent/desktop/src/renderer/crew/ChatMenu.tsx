import { Menu, type Anchor, type MenuEntry } from "../ui/index.js";

/** One row of a chat menu: an action, or a group that flies out to the right (`submenu`). */
export interface MenuAction {
  id: string; label: string; danger?: boolean; separated?: boolean;
  /** A check in the gutter: the current choice of a set. */
  checked?: boolean;
  /** The keys that run it, shown muted on the right. */
  shortcut?: string;
  /** Not available now; `hint` says why, on a muted line under the label. */
  disabled?: boolean;
  hint?: string;
  submenu?: MenuAction[];
  run(): void;
}

/** The shared Menu's entries for a list of actions, separators and submenus included. */
export function menuEntries(actions: readonly MenuAction[]): MenuEntry[] {
  return actions.flatMap((action): MenuEntry[] => [
    ...(action.separated ? [{ kind: "separator" as const, id: `${action.id}-separator` }] : []),
    {
      id: action.id, label: action.label, run: action.run,
      ...(action.danger ? { danger: true } : {}),
      ...(action.checked !== undefined ? { checked: action.checked } : {}),
      ...(action.shortcut ? { shortcut: action.shortcut } : {}),
      ...(action.disabled ? { disabled: true } : {}), ...(action.hint ? { hint: action.hint } : {}),
      ...(action.submenu ? { submenu: menuEntries(action.submenu) } : {}),
    },
  ]);
}

/**
 * A context menu at a point of the window, for a list of actions (bot, channel, thread and panel
 * menus), drawn by the shared `ui/Menu`: arrow keys and type-ahead, submenus to the right, Escape, a
 * click elsewhere or choosing an item close it and focus goes back to what opened it.
 */
export function ChatMenu({ label, at, actions, close, align }: {
  label: string; at: Anchor; actions: MenuAction[]; close: () => void;
  /** "end" lines the menu's right edge up with the anchor's (a trigger at the right of a row). */
  align?: "start" | "end";
}) {
  return <Menu label={label} anchor={at} entries={menuEntries(actions)} close={close} align={align} />;
}
