import { describe, expect, it } from "vitest";
import { checkAccelerator } from "./accelerator.js";
import { contextMenuItems, downloadName, type ContextParams } from "./context-menu.js";
import { applyPrefsChange, defaultPrefs, frameNeedsRestart, normalizedPrefs } from "./prefs.js";
import { isThemeValue, parseTheme, ThemeError } from "./theme.js";
import { clampBounds, parseWindowState } from "./window-state.js";

const themeError = (action: () => unknown) => { try { action(); } catch (error) { return error instanceof ThemeError ? error.key : "other"; } return null; };

describe("custom themes", () => {
  it("accepts known color tokens with plain values", () => {
    expect(parseTheme(JSON.stringify({ name: "Night", tokens: { "--color-accent": "#123456", "--color-surface": "light-dark(#fff, rgb(20 20 20))", "--color-line": "hsl(120deg 20% 30% / .5)" } })))
      .toEqual({ name: "Night", tokens: { "--color-accent": "#123456", "--color-surface": "light-dark(#fff, rgb(20 20 20))", "--color-line": "hsl(120deg 20% 30% / .5)" } });
  });
  it("rejects anything that could load a resource or style something else", () => {
    for (const value of ["url(https://example.com/x.png)", "#fff; background: url(x)", "red", "var(--color-ink)", "light-dark(#fff, url(x))", "rgb(1 2 3) url(x)", "expression(alert(1))", "#12345", "rgb(1,2)"]) {
      expect(isThemeValue(value), value).toBe(false);
      expect(themeError(() => parseTheme(JSON.stringify({ tokens: { "--color-accent": value } })))).toBe("appearance.error.themeValue");
    }
    expect(themeError(() => parseTheme(JSON.stringify({ tokens: { "--font-sans": "#fff" } })))).toBe("appearance.error.themeToken");
    expect(themeError(() => parseTheme(JSON.stringify({ tokens: { background: "#fff" } })))).toBe("appearance.error.themeToken");
    expect(themeError(() => parseTheme(JSON.stringify({ tokens: {}, css: "body{}" })))).toBe("appearance.error.themeField");
    expect(themeError(() => parseTheme(JSON.stringify({ tokens: {} })))).toBe("appearance.error.themeEmpty");
    expect(themeError(() => parseTheme("{"))).toBe("appearance.error.themeNotJson");
    expect(themeError(() => parseTheme(JSON.stringify([1])))).toBe("appearance.error.themeShape");
    expect(themeError(() => parseTheme("x".repeat(20_000)))).toBe("appearance.error.themeTooLarge");
  });
});

describe("window bounds", () => {
  const area = { x: 0, y: 25, width: 1440, height: 875 };
  it("keeps bounds that fit", () => expect(clampBounds({ x: 100, y: 100, width: 1000, height: 700 }, area)).toEqual({ x: 100, y: 100, width: 1000, height: 700 }));
  it("pulls an off-screen window back and shrinks a too-large one", () => {
    expect(clampBounds({ x: 3000, y: -400, width: 1000, height: 700 }, area)).toEqual({ x: 440, y: 25, width: 1000, height: 700 });
    expect(clampBounds({ x: 0, y: 0, width: 5000, height: 4000 }, area)).toEqual({ x: 0, y: 25, width: 1440, height: 875 });
    expect(clampBounds({ x: 10, y: 30, width: 100, height: 100 }, area)).toEqual({ x: 10, y: 30, width: 780, height: 600 });
  });
  it("reads only a complete saved state", () => {
    expect(parseWindowState({ x: 1, y: 2, width: 900, height: 700, maximized: true })).toEqual({ x: 1, y: 2, width: 900, height: 700, maximized: true });
    expect(parseWindowState({ x: 1, width: 900, height: 700 })).toBeNull();
    expect(parseWindowState("x")).toBeNull();
  });
});

describe("global shortcut accelerators", () => {
  it("spells accepted shortcuts canonically", () => {
    expect(checkAccelerator("ctrl+alt+c")).toEqual({ accelerator: "Control+Alt+C" });
    expect(checkAccelerator("CmdOrCtrl+Shift+Space")).toEqual({ accelerator: "CommandOrControl+Shift+Space" });
    expect(checkAccelerator("Option+Command+F12")).toEqual({ accelerator: "Alt+Command+F12" });
  });
  it("refuses shortcuts without a real modifier or with a bad key", () => {
    expect(checkAccelerator("C")).toEqual({ problem: "appearance.shortcut.noModifier" });
    expect(checkAccelerator("Shift+C")).toEqual({ problem: "appearance.shortcut.noModifier" });
    expect(checkAccelerator("Control+Alt")).toEqual({ problem: "appearance.shortcut.badKey" });
    expect(checkAccelerator("Control+Banana")).toEqual({ problem: "appearance.shortcut.badKey" });
    expect(checkAccelerator("Control+C+D")).toEqual({ problem: "appearance.shortcut.badKey" });
    expect(checkAccelerator("")).toEqual({ problem: "appearance.shortcut.empty" });
  });
});

describe("window frame", () => {
  it("is saved like any preference and needs a restart only where the title bar changes", () => {
    expect(defaultPrefs().windowFrame).toBe("standard");
    expect(normalizedPrefs({ windowFrame: "compact" }).windowFrame).toBe("compact");
    expect(normalizedPrefs({ windowFrame: "frameless" }).windowFrame).toBe("standard");
    expect(applyPrefsChange(defaultPrefs(), { windowFrame: "compact" }).windowFrame).toBe("compact");
    expect(() => applyPrefsChange(defaultPrefs(), { windowFrame: "none" })).toThrow("appearance.error.invalid");
    expect(frameNeedsRestart("darwin", "compact", "standard")).toBe(true);
    expect(frameNeedsRestart("darwin", "compact", "compact")).toBe(false);
    expect(frameNeedsRestart("darwin", "standard", null)).toBe(false);
    expect(frameNeedsRestart("linux", "compact", "standard")).toBe(false);
  });
});

describe("preferences", () => {
  it("falls back to defaults for broken saved values", () => {
    expect(normalizedPrefs({ theme: "neon", chatWidth: "wide", spellcheck: "yes", globalShortcut: null })).toEqual({ ...defaultPrefs(), chatWidth: "wide", globalShortcut: null });
  });
  it("accepts only known fields and choices", () => {
    expect(applyPrefsChange(defaultPrefs(), { textSize: "large", showSteps: false })).toMatchObject({ textSize: "large", showSteps: false });
    expect(() => applyPrefsChange(defaultPrefs(), { globalShortcut: "Control+X" })).toThrow("appearance.error.invalid");
    expect(() => applyPrefsChange(defaultPrefs(), { font: "comic" })).toThrow("appearance.error.invalid");
  });
});

describe("context menu", () => {
  const base: ContextParams = { isEditable: false, selectionText: "", misspelledWord: "", dictionarySuggestions: [], editFlags: { canCut: false, canCopy: false, canPaste: false, canSelectAll: true } };
  const labels = (params: Partial<ContextParams>, platform: NodeJS.Platform = "linux") => contextMenuItems({ ...base, ...params }, platform, (key) => key.replace("appearance.menu.", "").replace("appmenu.", "")).map((item) => item.type === "separator" ? "-" : item.label);
  it("offers nothing on plain text with no selection", () => expect(labels({})).toEqual([]));
  it("offers Copy for a selection, and Look Up on macOS", () => {
    expect(labels({ selectionText: "hello" })).toEqual(["copy"]);
    expect(labels({ selectionText: "hello" }, "darwin")).toEqual(["lookUp", "-", "copy"]);
  });
  it("offers spelling fixes and editing in a field", () => {
    expect(labels({ isEditable: true, misspelledWord: "helo", dictionarySuggestions: ["hello", "help"] })).toEqual(["hello", "help", "addToDictionary", "-", "undo", "redo", "-", "cut", "copy", "paste", "pasteMatch", "-", "selectAll"]);
  });
  it("offers Open and Copy Link on a web link, Copy and Save Image As on a picture, never a script link", () => {
    expect(labels({ linkURL: "https://example.com/a" })).toEqual(["openLink", "copyLink"]);
    expect(labels({ linkURL: "javascript:alert(1)" })).toEqual([]);
    expect(labels({ mediaType: "image", srcURL: "file:///tmp/a.png" })).toEqual(["copyImage", "saveImage"]);
    const items = contextMenuItems({ ...base, linkURL: "https://example.com/a" }, "linux", (key) => key);
    expect(items[1]).toMatchObject({ type: "item", action: { kind: "copyLink", url: "https://example.com/a" } });
  });
});

describe("downloads", () => {
  it("picks a free, safe name", () => {
    const taken = new Set(["report.pdf", "report (1).pdf"]);
    expect(downloadName("report.pdf", (name) => taken.has(name))).toBe("report (2).pdf");
    expect(downloadName("../../etc/passwd", () => false)).toBe("_.._etc_passwd");
    expect(downloadName("", () => false)).toBe("download");
  });
});
