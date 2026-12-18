import { Menu, type MenuEntry } from "./chat/Menu.js";

export interface MenuAction { id: string; label: string; danger?: boolean; separated?: boolean; run(): void }

/**
 * A context menu at a point of the window, for a list of actions (bot, channel, thread and panel
 * menus). It is the window's one menu (chat/Menu.tsx): arrow keys and type-ahead, Escape, a click
 * elsewhere or choosing an item close it and focus goes back to what opened it.
 */
export function ChatMenu({ label, at, actions, close }: { label: string; at: { x: number; y: number }; actions: MenuAction[]; close: () => void }) {
  const entries = actions.flatMap((action): MenuEntry[] => [
    ...(action.separated ? [{ kind: "separator" as const, id: `${action.id}-separator` }] : []),
    { id: action.id, label: action.label, ...(action.danger ? { danger: true } : {}), run: action.run },
  ]);
  return <Menu label={label} anchor={at} entries={entries} close={close} />;
}
