/**
 * The Crew window's keyboard shortcuts: one registry the window's key listener, the shortcut sheet,
 * Settings > Help, the palette and the app menu read. Features add theirs with `registerCrewShortcut`.
 */
import { crewMenuAccelerators } from "../../../crew-shortcut-accelerators.js";
import { t } from "../locales/use-locale.js";
import type { CrewShell } from "../shell.js";
import type { CrewView } from "../slots/types.js";

export type CrewShortcutGroup = "Navigation" | "Chats" | "Messages" | "Window";
export const crewShortcutGroups: readonly CrewShortcutGroup[] = ["Navigation", "Chats", "Messages", "Window"];
const groupKeys: Record<CrewShortcutGroup, string> = {
  Navigation: "shortcuts.group.navigation", Chats: "shortcuts.group.chats", Messages: "shortcuts.group.messages", Window: "shortcuts.group.window",
};
/** A group's heading in the window's language. */
export const groupLabel = (group: CrewShortcutGroup) => t(groupKeys[group]);

export type BuiltInShortcutId =
  | "palette" | "shortcuts" | "jump" | "previous-chat" | "next-chat" | "previous-attention" | "next-attention"
  | "new-bot" | "new-thread" | "bot-settings" | "pause-bot" | "stop" | "start-fresh"
  | "focus-composer" | "find" | "send" | "new-line" | "send-follow-up" | "edit-last" | "dictation" | "inbox"
  | "toggle-sidebar" | "settings" | "close";
/** A built-in id, or one a feature registered. */
export type CrewShortcutId = BuiltInShortcutId | (string & {});

/** The parts of a KeyboardEvent a shortcut reads. */
export interface KeyPress {
  key: string;
  code?: string;
  metaKey: boolean;
  ctrlKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
  repeat?: boolean;
}

/** What a shortcut's action gets: the press (none from the app menu), the menu's digit, the window. */
export interface ShortcutRun { event: KeyPress | null; index?: number; view: CrewView; shell: CrewShell }

export interface CrewShortcut {
  id: CrewShortcutId;
  group: CrewShortcutGroup;
  /** The locale key of what it does. */
  label: string;
  /** What it does, in the window's language. */
  readonly description: string;
  /** Key caps per platform; each inner list is one way to press it (alternatives are shown side by side). */
  keys: { mac: readonly (readonly string[])[]; other: readonly (readonly string[])[] };
  /** The app menu's accelerator, when the menu lists it. */
  accelerator?: string;
  /**
   * Whether this press triggers the shortcut. `typing` is true when focus is in a text field: only
   * Cmd/Ctrl combos fire there. Shortcuts a focused control already handles (sending, Escape) or the
   * app menu registers (Settings) are listed for the sheet and never match here.
   */
  matches(event: KeyPress, mac: boolean, typing: boolean): boolean;
  /** A feature's action; built-ins run in `CrewShortcuts`. Returns false to leave the press alone. */
  run?(context: ShortcutRun): boolean;
}

/** Platform-neutral key tokens: Mod is Cmd on macOS and Ctrl elsewhere. */
const macCaps: Record<string, string> = { Mod: "⌘", Shift: "⇧", Alt: "⌥", Ctrl: "⌃", Enter: "Return", ArrowUp: "↑", ArrowDown: "↓", Escape: "Esc" };
const otherCaps: Record<string, string> = { Mod: "Ctrl", Shift: "Shift", Alt: "Alt", Ctrl: "Ctrl", Enter: "Enter", ArrowUp: "↑", ArrowDown: "↓", Escape: "Esc" };
export function caps(...ways: string[][]): CrewShortcut["keys"] {
  return { mac: ways.map((way) => way.map((key) => macCaps[key] ?? key)), other: ways.map((way) => way.map((key) => otherCaps[key] ?? key)) };
}

/** Cmd on macOS, Ctrl elsewhere, and not the other one. */
export function modPressed(event: KeyPress, mac: boolean): boolean {
  return mac ? event.metaKey && !event.ctrlKey : event.ctrlKey && !event.metaKey;
}
export const letter = (event: KeyPress, name: string) => event.key.toLowerCase() === name || event.code === `Key${name.toUpperCase()}`;
/** Mod plus a key, with exactly the given Shift and Alt state. */
export const mod = (event: KeyPress, mac: boolean, shift: boolean, alt = false) => modPressed(event, mac) && event.shiftKey === shift && event.altKey === alt;
const bracket = (event: KeyPress, side: "Left" | "Right") =>
  event.code === `Bracket${side}` || event.key === (side === "Left" ? "[" : "]") || event.key === (side === "Left" ? "{" : "}");
/** Ctrl+Tab (Ctrl+Shift+Tab backwards) on every platform: the open bot's threads. */
export const ctrlTab = (event: KeyPress, shift: boolean) => event.ctrlKey && !event.metaKey && !event.altKey && event.shiftKey === shift && event.key === "Tab";
const bareAlt = (event: KeyPress, key: string) => event.altKey && !event.metaKey && !event.ctrlKey && !event.shiftKey && event.key === key;
const never = () => false;

/** The digit 1 to 9 of a Mod+digit press, or null. */
export function jumpIndex(event: KeyPress, mac: boolean): number | null {
  if (!mod(event, mac, false)) return null;
  const digit = /^Digit([1-9])$/.exec(event.code ?? "")?.[1] ?? (/^[1-9]$/.test(event.key) ? event.key : null);
  return digit ? Number(digit) : null;
}

/** A registry entry whose description follows the window's language. */
function shortcut(entry: Omit<CrewShortcut, "description">): CrewShortcut {
  return { ...entry, get description() { return t(entry.label); } };
}
const menu = crewMenuAccelerators;

const builtIns: CrewShortcut[] = [
  shortcut({ id: "palette", group: "Navigation", label: "shortcuts.palette", keys: caps(["Mod", "K"]),
    matches: (event, mac) => mod(event, mac, false) && letter(event, "k") }),
  shortcut({ id: "shortcuts", group: "Navigation", label: "tour.shortcut.help", keys: caps(["Mod", "/"], ["?"]), accelerator: menu.shortcuts,
    matches: (event, mac, typing) => (mod(event, mac, false) && (event.key === "/" || event.code === "Slash"))
      || (!typing && event.key === "?" && !event.metaKey && !event.ctrlKey && !event.altKey) }),
  shortcut({ id: "jump", group: "Navigation", label: "shortcuts.jump", keys: caps(["Mod", "1-9"]),
    matches: (event, mac) => jumpIndex(event, mac) !== null }),
  shortcut({ id: "previous-chat", group: "Navigation", label: "appearance.menu.previousChat", keys: caps(["Mod", "Shift", "["]),
    accelerator: menu["previous-chat"], matches: (event, mac) => mod(event, mac, true) && bracket(event, "Left") }),
  shortcut({ id: "next-chat", group: "Navigation", label: "appearance.menu.nextChat", keys: caps(["Mod", "Shift", "]"]),
    accelerator: menu["next-chat"], matches: (event, mac) => mod(event, mac, true) && bracket(event, "Right") }),
  shortcut({ id: "previous-attention", group: "Navigation", label: "shortcuts.previousAttention", keys: caps(["Alt", "ArrowUp"]),
    matches: (event, _mac, typing) => !typing && bareAlt(event, "ArrowUp") }),
  shortcut({ id: "next-attention", group: "Navigation", label: "shortcuts.nextAttention", keys: caps(["Alt", "ArrowDown"]),
    matches: (event, _mac, typing) => !typing && bareAlt(event, "ArrowDown") }),
  shortcut({ id: "inbox", group: "Navigation", label: "shortcuts.inbox", keys: caps(["Mod", "Shift", "I"]), accelerator: menu.inbox,
    matches: (event, mac) => mod(event, mac, true) && letter(event, "i") }),
  shortcut({ id: "new-bot", group: "Chats", label: "appearance.menu.newBot", keys: caps(["Mod", "N"]), accelerator: menu["new-bot"],
    matches: (event, mac) => mod(event, mac, false) && letter(event, "n") }),
  shortcut({ id: "new-thread", group: "Chats", label: "shortcuts.newThread", keys: caps(["Mod", "Shift", "N"]),
    matches: (event, mac) => mod(event, mac, true) && letter(event, "n") }),
  shortcut({ id: "bot-settings", group: "Chats", label: "shortcuts.botSettings", keys: caps(["Mod", "Shift", "E"]),
    matches: (event, mac) => mod(event, mac, true) && letter(event, "e") }),
  shortcut({ id: "pause-bot", group: "Chats", label: "shortcuts.pauseBot", keys: caps(["Mod", "Shift", "P"]),
    matches: (event, mac) => mod(event, mac, true) && letter(event, "p") }),
  shortcut({ id: "stop", group: "Chats", label: "shortcuts.stop", keys: caps(["Mod", "."]),
    matches: (event, mac) => mod(event, mac, false) && (event.key === "." || event.code === "Period") }),
  shortcut({ id: "start-fresh", group: "Chats", label: "shortcuts.startFresh", keys: caps(["Mod", "Shift", "K"]),
    matches: (event, mac) => mod(event, mac, true) && letter(event, "k") }),
  shortcut({ id: "focus-composer", group: "Messages", label: "shortcuts.focusComposer", keys: caps(["Mod", "L"]),
    matches: (event, mac) => mod(event, mac, false) && letter(event, "l") }),
  shortcut({ id: "find", group: "Messages", label: "appearance.menu.find", keys: caps(["Mod", "F"]), accelerator: menu.find,
    matches: (event, mac) => mod(event, mac, false) && letter(event, "f") }),
  shortcut({ id: "send", group: "Messages", label: "tour.shortcut.send", keys: caps(["Enter"]), matches: never }),
  shortcut({ id: "new-line", group: "Messages", label: "tour.shortcut.newline", keys: caps(["Shift", "Enter"]), matches: never }),
  // Keys the message box handles itself, listed for the sheet.
  shortcut({ id: "send-follow-up", group: "Messages", label: "nav.shortcutFollowUp", keys: caps(["Mod", "Enter"]), matches: never }),
  shortcut({ id: "edit-last", group: "Messages", label: "nav.shortcutEditLast", keys: caps(["ArrowUp"]), matches: never }),
  shortcut({ id: "dictation", group: "Messages", label: "nav.shortcutDictation", keys: caps(["Mod", "D"]), matches: never }),
  shortcut({ id: "toggle-sidebar", group: "Window", label: "appearance.menu.toggleSidebar", keys: caps(["Mod", "\\"]), accelerator: menu["toggle-sidebar"],
    matches: (event, mac) => mod(event, mac, false) && (event.key === "\\" || event.code === "Backslash") }),
  shortcut({ id: "settings", group: "Window", label: "tour.shortcut.settings", keys: caps(["Mod", ","]), accelerator: "CmdOrCtrl+,", matches: never }),
  shortcut({ id: "close", group: "Window", label: "tour.shortcut.close", keys: caps(["Escape"]), matches: never }),
];

const entries: CrewShortcut[] = [...builtIns];
/** Every shortcut, built-in and registered, in registration order. */
export const crewShortcuts: readonly CrewShortcut[] = entries;

/** Adds a feature's shortcut, with its own `run`. Call at the top level of the feature's file. */
export function registerCrewShortcut(entry: Omit<CrewShortcut, "description" | "run"> & { run: NonNullable<CrewShortcut["run"]> }): void {
  if (entries.some((existing) => existing.id === entry.id)) throw new Error(`The shortcut ${entry.id} is already registered.`);
  entries.push(shortcut(entry));
}

/** The first registry entry a press triggers, or undefined. */
export function shortcutFor(event: KeyPress, mac: boolean, typing: boolean): CrewShortcut | undefined {
  return entries.find((entry) => entry.matches(event, mac, typing));
}

export function shortcutKeys(id: CrewShortcutId, mac: boolean): readonly (readonly string[])[] {
  const entry = entries.find((item) => item.id === id);
  return entry ? (mac ? entry.keys.mac : entry.keys.other) : [];
}
