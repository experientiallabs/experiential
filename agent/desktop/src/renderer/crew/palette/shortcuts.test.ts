import { describe, expect, it } from "vitest";
import type { CrewRoster } from "../../../shared.js";
import { sidebarBots, sidebarChats, stepChat, stepToWanted } from "./order.js";
import { crewShortcuts, jumpIndex, shortcutFor, type CrewShortcutId, type KeyPress } from "./shortcuts.js";

const press = (key: string, mods: Partial<KeyPress> = {}): KeyPress => ({ key, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false, ...mods });
const cmd = (key: string, mods: Partial<KeyPress> = {}) => press(key, { metaKey: true, ...mods });
const ctrl = (key: string, mods: Partial<KeyPress> = {}) => press(key, { ctrlKey: true, ...mods });
const id = (event: KeyPress, mac: boolean, typing = false) => shortcutFor(event, mac, typing)?.id;

describe("crew shortcut registry", () => {
  const cases: [CrewShortcutId, KeyPress, KeyPress][] = [
    ["palette", cmd("k"), ctrl("k")],
    ["shortcuts", cmd("/"), ctrl("/")],
    ["new-bot", cmd("n"), ctrl("n")],
    ["new-thread", cmd("N", { shiftKey: true }), ctrl("N", { shiftKey: true })],
    ["jump", cmd("3", { code: "Digit3" }), ctrl("9")],
    ["previous-chat", cmd("{", { shiftKey: true, code: "BracketLeft" }), ctrl("[", { shiftKey: true })],
    ["next-chat", cmd("}", { shiftKey: true, code: "BracketRight" }), ctrl("}", { shiftKey: true })],
    ["toggle-sidebar", cmd("\\"), ctrl("\\")],
    ["stop", cmd("."), ctrl(".")],
    ["focus-composer", cmd("l"), ctrl("l")],
    ["find", cmd("f"), ctrl("F", { code: "KeyF" })],
    ["bot-settings", cmd("E", { shiftKey: true }), ctrl("E", { shiftKey: true })],
    ["pause-bot", cmd("P", { shiftKey: true }), ctrl("P", { shiftKey: true })],
    ["previous-attention", press("ArrowUp", { altKey: true }), press("ArrowUp", { altKey: true })],
    ["next-attention", press("ArrowDown", { altKey: true }), press("ArrowDown", { altKey: true })],
  ];
  it.each(cases)("%s matches Cmd on macOS and Ctrl elsewhere", (shortcut, mac, other) => {
    expect(id(mac, true)).toBe(shortcut);
    expect(id(other, false)).toBe(shortcut);
  });

  it("finds in the conversation with Mod+F, also while typing, and not with Shift", () => {
    expect(id(cmd("f"), true, true)).toBe("find");
    expect(id(cmd("F", { shiftKey: true }), true)).toBeUndefined();
    expect(crewShortcuts.find((entry) => entry.id === "find")!.group).toBe("Messages");
  });

  it("does not take the other platform's modifier", () => {
    expect(id(ctrl("k"), true)).toBeUndefined();
    expect(id(cmd("k"), false)).toBeUndefined();
    expect(id(cmd("k", { altKey: true }), true)).toBeUndefined();
  });

  it("matches Ctrl+Tab on every platform, also while typing", () => {
    expect(id(press("Tab", { ctrlKey: true }), true, true)).toBe("next-chat");
    expect(id(press("Tab", { ctrlKey: true, shiftKey: true }), false)).toBe("previous-chat");
    expect(id(press("Tab"), true)).toBeUndefined();
  });

  it("opens the sheet with ? only outside fields", () => {
    expect(id(press("?", { shiftKey: true }), true)).toBe("shortcuts");
    expect(id(press("?", { shiftKey: true }), true, true)).toBeUndefined();
    expect(id(cmd("/"), true, true)).toBe("shortcuts");
  });

  it("leaves Alt+arrows to text fields", () => {
    expect(id(press("ArrowUp", { altKey: true }), true, true)).toBeUndefined();
  });

  it("reads the jump digit from the key or the code", () => {
    expect(jumpIndex(cmd("1"), true)).toBe(1);
    expect(jumpIndex(ctrl("&", { code: "Digit7" }), false)).toBe(7);
    expect(jumpIndex(cmd("0"), true)).toBeNull();
    expect(jumpIndex(cmd("2", { shiftKey: true }), true)).toBeNull();
  });

  it("never matches the listed-only entries", () => {
    expect(id(cmd(","), true)).toBeUndefined();
    expect(id(press("Escape"), true)).toBeUndefined();
    expect(id(press("Enter"), false)).toBeUndefined();
  });

  it("shows mac glyphs on macOS and words elsewhere", () => {
    const palette = crewShortcuts.find((entry) => entry.id === "palette")!;
    expect(palette.keys.mac).toEqual([["⌘", "K"]]);
    expect(palette.keys.other).toEqual([["Ctrl", "K"]]);
    expect(new Set(crewShortcuts.map((entry) => entry.id)).size).toBe(crewShortcuts.length);
  });
});

const bot = (id: string, extra: Record<string, unknown> = {}) => ({ id, name: id, pinned: false, hidden: false, archivedAt: null, ...extra });
const roster = {
  bots: [bot("a"), bot("b", { pinned: true }), bot("c", { hidden: true }), bot("d", { archivedAt: 1 }), bot("e")],
  channels: [{ id: "x", pinned: false }, { id: "y", pinned: true }],
} as unknown as CrewRoster;

describe("sidebar order", () => {
  it("lists visible bots in roster order, then channels", () => {
    expect(sidebarBots(roster).map((entry) => entry.id)).toEqual(["a", "b", "e"]);
    expect(sidebarChats(roster).map((chat) => `${chat.kind}:${chat.id}`)).toEqual(["bot:a", "bot:b", "bot:e", "channel:x", "channel:y"]);
  });

  it("steps and wraps", () => {
    const order = sidebarChats(roster);
    expect(stepChat(order, { kind: "channel", id: "y" }, 1)).toEqual({ kind: "bot", id: "a" });
    expect(stepChat(order, { kind: "bot", id: "a" }, -1)).toEqual({ kind: "channel", id: "y" });
    expect(stepChat(order, { kind: "bot", id: "b", thread: "t" }, 1)).toEqual({ kind: "bot", id: "e" });
    expect(stepChat(order, null, -1)).toEqual({ kind: "channel", id: "y" });
    expect(stepChat([], null, 1)).toBeNull();
  });

  it("finds the next chat that needs attention, skipping the open one", () => {
    const order = sidebarChats(roster);
    const wanted = (chat: { id: string }) => chat.id === "a" || chat.id === "y";
    expect(stepToWanted(order, { kind: "bot", id: "a" }, 1, wanted)).toEqual({ kind: "channel", id: "y" });
    expect(stepToWanted(order, { kind: "channel", id: "y" }, 1, wanted)).toEqual({ kind: "bot", id: "a" });
    expect(stepToWanted(order, { kind: "bot", id: "a" }, -1, wanted)).toEqual({ kind: "channel", id: "y" });
    expect(stepToWanted(order, { kind: "bot", id: "a" }, 1, (chat) => chat.id === "a")).toBeNull();
    expect(stepToWanted(order, null, 1, wanted)).toEqual({ kind: "bot", id: "a" });
  });
});
