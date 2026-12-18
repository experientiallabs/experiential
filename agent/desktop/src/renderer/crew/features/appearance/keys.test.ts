import { describe, expect, it } from "vitest";
import { acceleratorOf, formatAccelerator } from "./keys.js";

const press = (code: string, mods: Partial<Record<"metaKey" | "ctrlKey" | "altKey" | "shiftKey", boolean>> = {}) => ({ code, metaKey: false, ctrlKey: false, altKey: false, shiftKey: false, ...mods });

describe("shortcut keys", () => {
  it("records a key press as an accelerator", () => {
    expect(acceleratorOf(press("KeyC", { ctrlKey: true, altKey: true }), true)).toBe("Control+Alt+C");
    expect(acceleratorOf(press("Space", { metaKey: true, shiftKey: true }), true)).toBe("Shift+Command+Space");
    expect(acceleratorOf(press("ArrowUp", { metaKey: true }), false)).toBe("Super+Up");
    expect(acceleratorOf(press("ControlLeft", { ctrlKey: true }), false)).toBeNull();
  });
  it("shows accelerators the way each system writes them", () => {
    expect(formatAccelerator("CmdOrCtrl+Shift+N", true)).toBe("⌘⇧N");
    expect(formatAccelerator("CmdOrCtrl+Shift+N", false)).toBe("Ctrl+Shift+N");
    expect(formatAccelerator("Control+Alt+C", true)).toBe("⌃⌥C");
  });
});
