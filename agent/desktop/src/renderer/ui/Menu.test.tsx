// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";
import { Menu, menuHasGutter, typeAheadIndex, type MenuEntry } from "./Menu.js";
import { click, mount, press } from "./test-helpers.js";

afterEach(() => { document.body.innerHTML = ""; });

const rows = () => [...document.querySelectorAll<HTMLButtonElement>(".ui-menu [role^=menuitem]")];

describe("Menu", () => {
  it("focuses the first row, moves with arrows, Home/End and type-ahead, and picks with click", () => {
    const run = vi.fn();
    const entries: MenuEntry[] = [
      { id: "a", label: "Archive", run: () => {} }, { id: "sep", kind: "separator" },
      { id: "b", label: "Rename", run }, { id: "c", label: "Remove", danger: true, run: () => {} },
    ];
    const close = vi.fn();
    mount(<Menu entries={entries} anchor={{ x: 10, y: 10 }} label="Chat" close={close} />);
    expect(document.activeElement).toBe(rows()[0]);
    press("ArrowDown");
    expect(document.activeElement).toBe(rows()[1]);
    press("End");
    expect(document.activeElement?.textContent).toBe("Remove");
    press("Home");
    press("r");
    expect(document.activeElement?.textContent).toBe("Rename");
    click(rows()[1]);
    expect(close).toHaveBeenCalled();
    expect(run).toHaveBeenCalled();
  });

  it("is at least as wide as asked (a Select field's width)", () => {
    mount(<Menu entries={[{ id: "a", label: "Blank chat", run: () => {} }]} anchor={{ left: 10, top: 10, right: 618, bottom: 42 }} label="Start from" close={() => {}} width={608} />);
    const menu = document.querySelector<HTMLElement>(".ui-menu")!;
    expect(menu.style.minWidth).toContain("608px");
    expect(menu.style.maxWidth).toContain("608px");
  });

  it("caps its height when asked (a long Select list scrolls near its field)", () => {
    const entries: MenuEntry[] = Array.from({ length: 40 }, (_, index) => ({ id: `t${index}`, label: `Template ${index}`, run: () => {} }));
    mount(<Menu entries={entries} anchor={{ left: 10, top: 10, right: 300, bottom: 42 }} label="Start from" close={() => {}} maxHeight={320} />);
    const menu = document.querySelector<HTMLElement>(".ui-menu")!;
    expect(menu.style.maxHeight).toBe("320px");
  });

  it("renders inside the open modal dialog it was opened from, so it is not inert behind it", () => {
    const dialog = document.createElement("dialog");
    dialog.setAttribute("open", "");
    const trigger = document.createElement("button");
    dialog.append(trigger);
    document.body.append(dialog);
    trigger.focus();
    mount(<Menu entries={[{ id: "a", label: "One", run: () => {} }]} anchor={{ x: 0, y: 0 }} label="M" close={() => {}} />);
    expect(dialog.querySelector(".ui-menu")).not.toBeNull();
  });

  it("closes on Escape and on a press outside", () => {
    const close = vi.fn();
    mount(<Menu entries={[{ id: "a", label: "One", run: () => {} }]} anchor={{ x: 0, y: 0 }} label="M" close={close} />);
    press("Escape");
    expect(close).toHaveBeenCalledTimes(1);
    document.body.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true }));
    expect(close).toHaveBeenCalledTimes(2);
  });

  it("leaves a press on its opener to the opener's toggle", () => {
    const close = vi.fn();
    const opener = document.createElement("button");
    document.body.append(opener);
    opener.focus();
    mount(<Menu entries={[{ id: "a", label: "One", run: () => {} }]} anchor={{ x: 0, y: 0 }} label="M" close={close} />);
    opener.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true }));
    expect(close).not.toHaveBeenCalled();
  });

  it("opens a submenu with ArrowRight, closes it with ArrowLeft, and a submenu pick closes the chain", () => {
    const close = vi.fn();
    const pick = vi.fn();
    mount(<Menu label="Thread" close={close} anchor={{ x: 0, y: 0 }} entries={[
      { id: "snooze", label: "Snooze", submenu: [{ id: "hour", label: "One hour", run: pick }, { id: "day", label: "Tomorrow", run: pick }] },
    ]} />);
    press("ArrowRight");
    expect(document.querySelectorAll(".ui-menu")).toHaveLength(2);
    expect(document.activeElement?.textContent).toBe("One hour");
    press("ArrowLeft");
    expect(document.querySelectorAll(".ui-menu")).toHaveLength(1);
    expect(document.activeElement?.textContent).toContain("Snooze");
    press("ArrowRight");
    click(document.activeElement);
    expect(pick).toHaveBeenCalledTimes(1);
    expect(close).toHaveBeenCalled();
  });

  it("in a right-to-left window, ArrowLeft opens a submenu and ArrowRight closes it", () => {
    document.documentElement.dir = "rtl";
    try {
      mount(<Menu label="Thread" close={() => {}} anchor={{ x: 0, y: 0 }} entries={[
        { id: "snooze", label: "Snooze", submenu: [{ id: "hour", label: "One hour", run: () => {} }] },
      ]} />);
      press("ArrowRight");
      expect(document.querySelectorAll(".ui-menu")).toHaveLength(1);
      press("ArrowLeft");
      expect(document.querySelectorAll(".ui-menu")).toHaveLength(2);
      expect(document.activeElement?.textContent).toBe("One hour");
      press("ArrowRight");
      expect(document.querySelectorAll(".ui-menu")).toHaveLength(1);
    } finally { document.documentElement.dir = ""; }
  });

  it("names a row by its label only; the shortcut is shown, not read into the name", () => {
    mount(<Menu entries={[{ id: "a", label: "Archive chat", shortcut: "⌘⇧P", run: () => {} }]} anchor={{ x: 0, y: 0 }} label="M" close={() => {}} />);
    expect(document.querySelector(".ui-menu-shortcut")?.getAttribute("aria-hidden")).toBe("true");
  });

  it("marks the checked row with a check and reserves the gutter on every row", () => {
    mount(<Menu label="Time" close={() => {}} anchor={{ x: 0, y: 0 }} entries={[
      { id: "1", label: "1 minute", checked: false, run: () => {} }, { id: "5", label: "5 minutes", checked: true, run: () => {} },
    ]} />);
    expect(rows().every((row) => row.querySelector(".ui-menu-icon"))).toBe(true);
    expect(rows()[1]?.getAttribute("aria-checked")).toBe("true");
    expect(rows()[1]?.querySelector(".ui-menu-icon svg")).not.toBeNull();
  });
});

describe("menu helpers", () => {
  it("draws the gutter for all rows or none", () => {
    expect(menuHasGutter([{ id: "a", label: "A" }])).toBe(false);
    expect(menuHasGutter([{ id: "a", label: "A" }, { id: "b", label: "B", checked: false }])).toBe(true);
  });
  it("type-ahead moves on with a new letter and stays with a longer prefix", () => {
    const labels = ["Rename", "Remove", "Archive"];
    expect(typeAheadIndex(labels, "r", 0)).toBe(1);
    expect(typeAheadIndex(labels, "re", 0)).toBe(0);
    expect(typeAheadIndex(labels, "rem", 0)).toBe(1);
    expect(typeAheadIndex(labels, "z", 0)).toBeUndefined();
  });

  it("mounts inside the open modal dialog that holds its opener, so it is not hidden behind the top layer", () => {
    const dialog = document.createElement("dialog");
    dialog.setAttribute("open", "");
    const opener = document.createElement("button");
    dialog.append(opener);
    document.body.append(dialog);
    opener.focus();
    mount(<Menu entries={[{ id: "a", label: "Alpha", run: () => {} }]} anchor={{ x: 10, y: 10 }} label="Pick" close={() => {}} />);
    expect(document.querySelector(".ui-menu")?.parentElement).toBe(dialog);
  });
});
