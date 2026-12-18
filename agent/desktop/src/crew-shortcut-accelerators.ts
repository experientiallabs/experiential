/**
 * The app menu's accelerators for Crew window shortcuts, in Electron's spelling. The window's one
 * shortcut registry (renderer/crew/palette/shortcuts.ts) handles the key press; the menu shows these
 * without registering them, so a press runs once. A unit test checks each one matches its registry entry.
 */
export const crewMenuAccelerators = {
  "new-bot": "CmdOrCtrl+N",
  "new-channel": "CmdOrCtrl+Alt+N",
  "previous-chat": "CmdOrCtrl+Shift+[",
  "next-chat": "CmdOrCtrl+Shift+]",
  "toggle-sidebar": "CmdOrCtrl+\\",
  find: "CmdOrCtrl+F",
  inbox: "CmdOrCtrl+Shift+I",
  shortcuts: "CmdOrCtrl+/",
} as const;

export type CrewMenuShortcut = keyof typeof crewMenuAccelerators | "jump";

/** Cmd/Ctrl plus a digit opens bot 1 to 9. */
export const jumpAccelerator = (number: number) => `CmdOrCtrl+${number}`;
