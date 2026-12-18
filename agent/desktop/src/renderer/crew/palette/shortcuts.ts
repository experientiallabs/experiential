/** The Crew window's keyboard shortcuts: one registry the listener, the shortcut sheet and the palette read. */

export type CrewShortcutGroup = "Navigation" | "Chats" | "Messages" | "Window";
export const crewShortcutGroups: readonly CrewShortcutGroup[] = ["Navigation", "Chats", "Messages", "Window"];

export type CrewShortcutId =
  | "palette" | "shortcuts" | "jump" | "previous-chat" | "next-chat" | "previous-attention" | "next-attention"
  | "new-bot" | "new-thread" | "bot-settings" | "pause-bot" | "stop"
  | "focus-composer" | "find" | "send" | "new-line" | "inbox"
  | "toggle-sidebar" | "settings" | "close";

/** The parts of a KeyboardEvent a shortcut reads. */
export interface KeyPress {
  key: string;
  code?: string;
  metaKey: boolean;
  ctrlKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
}

export interface CrewShortcut {
  id: CrewShortcutId;
  group: CrewShortcutGroup;
  description: string;
  /** Key caps per platform; each inner list is one way to press it (alternatives are shown side by side). */
  keys: { mac: readonly (readonly string[])[]; other: readonly (readonly string[])[] };
  /**
   * Whether this press triggers the shortcut. `typing` is true when focus is in a text field: only
   * Cmd/Ctrl combos fire there. Shortcuts the app or a focused control already handles (Settings,
   * Escape, sending) are listed for the sheet and never match here.
   */
  matches(event: KeyPress, mac: boolean, typing: boolean): boolean;
}

/** Platform-neutral key tokens: Mod is Cmd on macOS and Ctrl elsewhere. */
const macCaps: Record<string, string> = { Mod: "⌘", Shift: "⇧", Alt: "⌥", Ctrl: "⌃", Enter: "Return", ArrowUp: "↑", ArrowDown: "↓", Escape: "Esc" };
const otherCaps: Record<string, string> = { Mod: "Ctrl", Shift: "Shift", Alt: "Alt", Ctrl: "Ctrl", Enter: "Enter", ArrowUp: "↑", ArrowDown: "↓", Escape: "Esc" };
function caps(...ways: string[][]): CrewShortcut["keys"] {
  return { mac: ways.map((way) => way.map((key) => macCaps[key] ?? key)), other: ways.map((way) => way.map((key) => otherCaps[key] ?? key)) };
}

/** Cmd on macOS, Ctrl elsewhere, and not the other one. */
export function modPressed(event: KeyPress, mac: boolean): boolean {
  return mac ? event.metaKey && !event.ctrlKey : event.ctrlKey && !event.metaKey;
}
const letter = (event: KeyPress, name: string) => event.key.toLowerCase() === name || event.code === `Key${name.toUpperCase()}`;
/** Mod plus a key, with exactly the given Shift state and no Alt. */
const mod = (event: KeyPress, mac: boolean, shift: boolean) => modPressed(event, mac) && event.shiftKey === shift && !event.altKey;
const bracket = (event: KeyPress, side: "Left" | "Right") =>
  event.code === `Bracket${side}` || event.key === (side === "Left" ? "[" : "]") || event.key === (side === "Left" ? "{" : "}");
const ctrlTab = (event: KeyPress, shift: boolean) => event.ctrlKey && !event.metaKey && !event.altKey && event.shiftKey === shift && event.key === "Tab";
const bareAlt = (event: KeyPress, key: string) => event.altKey && !event.metaKey && !event.ctrlKey && !event.shiftKey && event.key === key;
const never = () => false;

/** The digit 1 to 9 of a Mod+digit press, or null. */
export function jumpIndex(event: KeyPress, mac: boolean): number | null {
  if (!mod(event, mac, false)) return null;
  const digit = /^Digit([1-9])$/.exec(event.code ?? "")?.[1] ?? (/^[1-9]$/.test(event.key) ? event.key : null);
  return digit ? Number(digit) : null;
}

export const crewShortcuts: readonly CrewShortcut[] = [
  { id: "palette", group: "Navigation", description: "Open the command palette", keys: caps(["Mod", "K"]),
    matches: (event, mac) => mod(event, mac, false) && letter(event, "k") },
  { id: "shortcuts", group: "Navigation", description: "Show keyboard shortcuts", keys: caps(["Mod", "/"], ["?"]),
    matches: (event, mac, typing) => (mod(event, mac, false) && (event.key === "/" || event.code === "Slash"))
      || (!typing && event.key === "?" && !event.metaKey && !event.ctrlKey && !event.altKey) },
  { id: "jump", group: "Navigation", description: "Open bot 1 to 9 in the sidebar", keys: caps(["Mod", "1-9"]),
    matches: (event, mac) => jumpIndex(event, mac) !== null },
  { id: "previous-chat", group: "Navigation", description: "Previous chat", keys: caps(["Mod", "Shift", "["], ["Ctrl", "Shift", "Tab"]),
    matches: (event, mac) => (mod(event, mac, true) && bracket(event, "Left")) || ctrlTab(event, true) },
  { id: "next-chat", group: "Navigation", description: "Next chat", keys: caps(["Mod", "Shift", "]"], ["Ctrl", "Tab"]),
    matches: (event, mac) => (mod(event, mac, true) && bracket(event, "Right")) || ctrlTab(event, false) },
  { id: "previous-attention", group: "Navigation", description: "Previous chat with a new reply or approval", keys: caps(["Alt", "ArrowUp"]),
    matches: (event, _mac, typing) => !typing && bareAlt(event, "ArrowUp") },
  { id: "next-attention", group: "Navigation", description: "Next chat with a new reply or approval", keys: caps(["Alt", "ArrowDown"]),
    matches: (event, _mac, typing) => !typing && bareAlt(event, "ArrowDown") },
  { id: "new-bot", group: "Chats", description: "New bot", keys: caps(["Mod", "N"]),
    matches: (event, mac) => mod(event, mac, false) && letter(event, "n") },
  { id: "new-thread", group: "Chats", description: "New thread with the open bot", keys: caps(["Mod", "Shift", "N"]),
    matches: (event, mac) => mod(event, mac, true) && letter(event, "n") },
  { id: "bot-settings", group: "Chats", description: "Open the bot's settings", keys: caps(["Mod", "Shift", "E"]),
    matches: (event, mac) => mod(event, mac, true) && letter(event, "e") },
  { id: "pause-bot", group: "Chats", description: "Pause or resume the open bot", keys: caps(["Mod", "Shift", "P"]),
    matches: (event, mac) => mod(event, mac, true) && letter(event, "p") },
  { id: "stop", group: "Chats", description: "Stop the open chat's work", keys: caps(["Mod", "."]),
    matches: (event, mac) => mod(event, mac, false) && (event.key === "." || event.code === "Period") },
  { id: "focus-composer", group: "Messages", description: "Focus the message box", keys: caps(["Mod", "L"]),
    matches: (event, mac) => mod(event, mac, false) && letter(event, "l") },
  { id: "inbox", group: "Navigation", description: "Show or hide the inbox", keys: caps(["Mod", "Shift", "I"]),
    matches: (event, mac) => mod(event, mac, true) && letter(event, "i") },
  { id: "find", group: "Messages", description: "Find in this conversation", keys: caps(["Mod", "F"]),
    matches: (event, mac) => mod(event, mac, false) && letter(event, "f") },
  { id: "send", group: "Messages", description: "Send the message", keys: caps(["Enter"]), matches: never },
  { id: "new-line", group: "Messages", description: "New line", keys: caps(["Shift", "Enter"]), matches: never },
  { id: "toggle-sidebar", group: "Window", description: "Show or hide the sidebar", keys: caps(["Mod", "\\"]),
    matches: (event, mac) => mod(event, mac, false) && (event.key === "\\" || event.code === "Backslash") },
  { id: "settings", group: "Window", description: "Settings", keys: caps(["Mod", ","]), matches: never },
  { id: "close", group: "Window", description: "Close a dialog or menu", keys: caps(["Escape"]), matches: never },
];

/** The first registry entry a press triggers, or undefined. */
export function shortcutFor(event: KeyPress, mac: boolean, typing: boolean): CrewShortcut | undefined {
  return crewShortcuts.find((shortcut) => shortcut.matches(event, mac, typing));
}

export function shortcutKeys(id: CrewShortcutId, mac: boolean): readonly (readonly string[])[] {
  const shortcut = crewShortcuts.find((entry) => entry.id === id);
  return shortcut ? (mac ? shortcut.keys.mac : shortcut.keys.other) : [];
}
